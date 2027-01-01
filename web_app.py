"""Local web page for the voice agent. Run it, then open http://localhost:8000"""
import base64
import hmac
import json
import os
import sys
import threading
import time
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from google import genai
from google.genai import types

import voice_agent as va

# Defaults are for your own computer. Docker and hosting change them with variables.
PORT = int(os.getenv("PORT", "8000"))
HOST = os.getenv("HOST", "127.0.0.1")
PASSWORD = os.getenv("APP_PASSWORD", "")
DAILY_LIMIT = int(os.getenv("DAILY_LIMIT", "200"))  # POST requests per day
MAX_BYTES = 5_000_000  # about 2.5 minutes of 16 kHz audio
ALLOWED_HOSTS = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"} | {
    name.strip() for name in os.getenv("ALLOWED_HOSTS", "").split(",") if name.strip()}
PAGE = Path(__file__).with_name("index.html")

lock = threading.Lock()  # one caller at a time
history: list = []
client = None
used = {"day": None, "count": 0}  # resets at midnight and on restart


def password_ok(header: str) -> bool:
    """Check the browser's Basic login. Any user name; the password must match."""
    if not PASSWORD:
        return True
    try:
        kind, value = header.split(" ", 1)
        given = base64.b64decode(value).decode().split(":", 1)[1]
    except (ValueError, IndexError):
        return False
    return kind == "Basic" and hmac.compare_digest(given.encode(), PASSWORD.encode())


def within_limit() -> bool:
    today = date.today()
    if used["day"] != today:
        used.update(day=today, count=0)
    used["count"] += 1
    return used["count"] <= DAILY_LIMIT


def serve(handler) -> None:
    if HOST != "127.0.0.1" and len(PASSWORD) < 12:
        sys.exit("Set APP_PASSWORD (12 or more characters) before opening to a network.")
    print(f"Open http://localhost:{PORT}  (Ctrl+C to stop)")
    ThreadingHTTPServer((HOST, PORT), handler).serve_forever()


def handle_turn(wav: bytes) -> dict:
    timings = {}
    user_text = va.timed("STT", timings, va.speech_to_text, client, wav)
    if not user_text:
        return {"error": "I didn't hear any words. Please try again."}
    reply = va.timed("LLM", timings, va.think, client, history, user_text)
    result = {"you": user_text, "agent": reply, "timings": timings, "audio": ""}
    try:
        speech = va.timed("TTS", timings, va.text_to_speech, reply)
        result["audio"] = base64.b64encode(speech).decode()
    except Exception as error:  # the booking may be saved, so still show the text
        result["warning"] = f"Voice failed: {error}"
    return result


def appointments() -> list:
    return va.clinic._load()


class Handler(BaseHTTPRequestHandler):
    def send(self, status: int, body: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, data, status: int = 200) -> None:
        self.send(status, json.dumps(data).encode(), "application/json")

    def allowed(self) -> bool:
        """Every request passes here: known address, password, then daily limit."""
        if self.headers.get("Host") not in ALLOWED_HOSTS:
            self.send_json({"error": "Forbidden"}, 403)
        elif not password_ok(self.headers.get("Authorization", "")):
            if self.headers.get("Authorization"):
                time.sleep(1)  # slows down password guessing
            self.send_response(401)  # makes the browser ask for the password
            self.send_header("WWW-Authenticate", 'Basic realm="VaaniDesk"')
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif self.command == "POST" and not within_limit():
            self.send_json({"error": "Daily limit reached. Try again tomorrow."}, 429)
        else:
            return True
        return False

    def do_GET(self):
        if not self.allowed():
            return
        if self.path == "/":
            self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/appointments":
            self.send_json(appointments())
        else:
            self.send_json({"error": "Not found"}, 404)

    def do_POST(self):
        if not self.allowed():
            return
        # Other websites cannot send this content type here without permission.
        if self.headers.get("Content-Type") != "audio/wav":
            return self.send_json({"error": "Expected audio/wav"}, 415)
        size = int(self.headers.get("Content-Length") or 0)
        if size > MAX_BYTES:
            return self.send_json({"error": "Recording is too long."}, 413)
        body = self.rfile.read(size)
        try:
            with lock:
                if self.path == "/api/turn":
                    self.send_json(handle_turn(body))
                elif self.path == "/api/reset":
                    history.clear()
                    va.clinic.pending = va.clinic.last_saved = None
                    self.send_json({"ok": True})
                else:
                    self.send_json({"error": "Not found"}, 404)
        except Exception as error:
            print(f"Error: {error}")
            self.send_json({"error": str(error)}, 500)


def main() -> None:
    global client
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        sys.exit("Set GEMINI_API_KEY first (see README.md).")
    retry = types.HttpRetryOptions(attempts=4)
    client = genai.Client(http_options=types.HttpOptions(retry_options=retry))
    serve(Handler)


if __name__ == "__main__":
    main()