"""VaaniDesk Studio: create voice agents, call them, and review call history."""
import base64
import json
import os
import sys
import uuid
from urllib.parse import parse_qs, urlsplit
from datetime import datetime
from pathlib import Path

from google import genai
from google.genai import types

import rag
import realtime_app as rt
import summary
import voice_agent as va
import web_app
from db import Database, SqlClinic

HERE = Path(__file__).parent
PAGE = HERE / "studio.html"
FIELDS = ("name", "business", "greeting", "instructions", "facts")
RULES = (
    " You are on a phone call. Reply in one or two short sentences of plain spoken "
    "language with no lists or markdown, and ask one question at a time. You are a "
    "woman, so use feminine verb forms in Hindi. To book, collect name, phone number, "
    "day and time, then call propose_booking and read the details back, spelling the "
    "name. Call confirm_booking only after the caller agrees. Never say something is "
    "booked or saved unless a tool returned that."
)
TEMPLATES = [
    {"id": "clinic", "name": "Asha", "business": "Demo Dental Clinic",
     "greeting": "Hello, this is Asha from Demo Dental Clinic. How can I help you?",
     "instructions": "Be calm and caring. For severe pain, tell the caller to visit a hospital.",
     "facts": "Consultation 500 rupees. Cleaning from 1200 rupees. Address: 12 Example Road."},
    {"id": "salon", "name": "Riya", "business": "Demo Salon",
     "greeting": "Hi, this is Riya from Demo Salon. Would you like to book a visit?",
     "instructions": "Be cheerful. Ask which service the caller wants.",
     "facts": "Haircut 300 rupees. Hair spa 900 rupees. Facial 800 rupees."},
    {"id": "restaurant", "name": "Meera", "business": "Demo Restaurant",
     "greeting": "Hello, Demo Restaurant, Meera speaking. Would you like a table?",
     "instructions": "Take table bookings. Ask how many people are coming and say it aloud.",
     "facts": "Vegetarian food. Meal for two is about 900 rupees. Free parking."},
]
current = None  # the call in progress (one at a time)
plain_stream_turn = rt.stream_turn


def database() -> Database:
    db = Database(Path(os.getenv("DATA_DIR") or HERE) / "vaanidesk.db")
    db.import_json(HERE, TEMPLATES)  # does nothing once agents exist
    return db


def save_agent(data: dict) -> dict:
    agent = {key: str(data.get(key, "")).strip()[:1500] for key in FIELDS}
    if not (agent["name"] and agent["business"] and agent["greeting"]):
        raise ValueError("Name, business and greeting are required.")
    db = database()
    known = {a["id"] for a in db.agents()}
    agent["id"] = data.get("id") if data.get("id") in known else uuid.uuid4().hex[:8]
    db.save_agent(agent)
    return agent


def load_agent(db: Database, agent: dict, client) -> None:
    """Give the voice pipeline this agent's prompt, bookings and documents."""
    va.SYSTEM_PROMPT = (f"You are {agent['name']}, the receptionist at {agent['business']}. "
                        f"{agent['instructions']}{RULES} You already greeted the caller "
                        f"with: {agent['greeting']}")
    va.clinic = SqlClinic(db, agent["id"])
    va.clinic.facts = agent["facts"]
    va.clinic.client = client


def start_call(agent_id: str) -> dict:
    global current
    db = database()
    agent = next((a for a in db.agents() if a["id"] == agent_id), None)
    if not agent:
        raise ValueError("Agent not found.")
    load_agent(db, agent, web_app.client)
    web_app.history.clear()
    current = {"id": uuid.uuid4().hex[:8], "agent_id": agent["id"],
               "started": f"{datetime.now():%Y-%m-%d %H:%M}", "outcome": "No change",
               "turns": []}
    audio = va.text_to_speech(agent["greeting"])
    return {"greeting": agent["greeting"], "audio": base64.b64encode(audio).decode()}


def add_document(agent_id: str, name: str, data: bytes) -> dict:
    db = database()
    if agent_id not in {a["id"] for a in db.agents()}:
        raise ValueError("Save the agent first.")
    passages = rag.chunk(rag.read_document(name, data))
    vectors = rag.embed(web_app.client, passages, "RETRIEVAL_DOCUMENT")
    db.save_document(agent_id, name[:100], passages, vectors)
    return {"source": name[:100], "passages": len(passages)}


def record_call() -> None:
    database().save_call(current)


def end_call() -> dict:
    """Summarise the call that just ended and store it."""
    if current is None or not current["turns"]:
        return {}
    result = summary.summarise(web_app.client, current)
    database().save_summary(current["id"], result)
    print("Summary:", json.dumps(result, ensure_ascii=False))
    return result


def recorded_stream_turn(wav: bytes, emit) -> None:
    """Run a normal turn and keep a copy of what was said."""
    if current is None:
        return emit({"type": "error", "text": "Press Start call first."})
    turn = {}

    va.clinic.sources = []

    def keep(event: dict) -> None:
        if event["type"] == "you":
            turn["you"] = event["text"]
        elif event["type"] == "agent":
            event["sources"] = va.clinic.sources
            turn["agent"] = event["text"]
            current["turns"].append(turn)
            saved = va.clinic.last_saved
            if saved:
                current["outcome"] = "Cancelled" if "cancelled" in saved else "Booked"
            record_call()  # save now, in case the caller interrupts
        elif event["type"] == "done" and "agent" in turn:
            times = event["timings"]
            turn["seconds"] = round(sum(times.get(k, 0) for k in ("STT", "LLM", "TTS")), 2)
            record_call()
        emit(event)

    plain_stream_turn(wav, keep)


rt.stream_turn = recorded_stream_turn


class Handler(rt.Handler):
    def do_GET(self):
        routes = {"/api/agents": lambda: database().agents(),
                  "/api/calls": lambda: database().calls(),
                  "/api/analytics": lambda: database().analytics()}
        url = urlsplit(self.path)
        if url.path == "/api/documents":
            agent_id = parse_qs(url.query).get("agent", [""])[0]
            if self.allowed():
                self.send_json(database().documents(agent_id))
            return
        if self.path != "/" and self.path not in routes:
            return super().do_GET()
        if not self.allowed():
            return
        if self.path == "/":
            self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        else:
            self.send_json(routes[self.path]())

    def upload(self, query: dict):
        """The file is the request body; ?agent= and ?name= say where it goes."""
        # This content type stops other websites from posting here.
        size = int(self.headers.get("Content-Length") or 0)
        if (self.headers.get("Content-Type") != "application/octet-stream"
                or size > 2_000_000):
            return self.send_json({"error": "Bad request, or file over 2 MB."}, 400)
        try:
            data = self.rfile.read(size)
            agent_id, name = query.get("agent", [""])[0], query.get("name", [""])[0]
            with web_app.lock:
                if size:
                    self.send_json(add_document(agent_id, name, data))
                else:  # an empty body removes the file
                    database().delete_document(agent_id, name)
                    self.send_json({"source": name, "passages": 0})
        except Exception as error:
            print(f"Error: {error}")
            self.send_json({"error": str(error)}, 400)

    def do_POST(self):
        url = urlsplit(self.path)
        if url.path == "/api/documents":
            if self.allowed():
                self.upload(parse_qs(url.query))
            return
        if self.path not in ("/api/agents", "/api/call", "/api/end"):
            return super().do_POST()
        if not self.allowed():
            return
        # Requiring JSON stops other websites from posting here.
        size = int(self.headers.get("Content-Length") or 0)
        if self.headers.get("Content-Type") != "application/json" or size > 20_000:
            return self.send_json({"error": "Bad request"}, 400)
        try:
            data = json.loads(self.rfile.read(size))
            with web_app.lock:
                if self.path == "/api/agents":
                    self.send_json(save_agent(data))
                elif self.path == "/api/end":
                    self.send_json(end_call())
                else:
                    self.send_json(start_call(data.get("id")))
        except Exception as error:
            print(f"Error: {error}")
            self.send_json({"error": str(error)}, 400)


def main() -> None:
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        sys.exit("Set GEMINI_API_KEY first (see README.md).")
    retry = types.HttpRetryOptions(attempts=4)
    web_app.client = genai.Client(http_options=types.HttpOptions(retry_options=retry))
    web_app.serve(Handler)


if __name__ == "__main__":
    main()