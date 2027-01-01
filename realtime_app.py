"""Hands-free call page. Run it, then open http://localhost:8000"""
import base64
import json
import os
import re
import sys
from pathlib import Path

from google import genai
from google.genai import types

import voice_agent as va
import web_app

PAGE = Path(__file__).with_name("realtime.html")


def sentences(text: str) -> list:
    """Split after . ! ? or the Hindi full stop, but not inside '10 a.m. tomorrow'."""
    parts = re.split(r"(?<=[.!?\u0964])\s+(?=[A-Z\u0900-\u097f])", text.strip())
    return [p for p in parts if p]


def stream_turn(wav: bytes, emit) -> None:
    """Send each result to the browser as soon as it is ready."""
    timings = {}
    user_text = va.timed("STT", timings, va.speech_to_text, web_app.client, wav)
    if not user_text:
        return emit({"type": "done", "timings": timings})
    emit({"type": "you", "text": user_text})
    reply = va.timed("LLM", timings, va.think, web_app.client, web_app.history, user_text)
    emit({"type": "agent", "text": reply})
    for number, sentence in enumerate(sentences(reply)):
        label = "TTS" if number == 0 else f"TTS{number + 1}"
        speech = va.timed(label, timings, va.text_to_speech, sentence)
        emit({"type": "audio", "data": base64.b64encode(speech).decode()})
    emit({"type": "done", "timings": timings})


class Handler(web_app.Handler):
    def do_GET(self):
        if self.path != "/":
            return super().do_GET()
        if self.allowed():
            self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        if self.path != "/api/stream":
            return super().do_POST()
        if not self.allowed():
            return
        size = int(self.headers.get("Content-Length") or 0)
        if self.headers.get("Content-Type") != "audio/wav" or size > web_app.MAX_BYTES:
            return self.send_json({"error": "Bad request"}, 400)
        wav = self.rfile.read(size)
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        def emit(event: dict) -> None:  # one JSON object per line
            self.wfile.write((json.dumps(event) + "\n").encode())
            self.wfile.flush()

        try:
            with web_app.lock:
                stream_turn(wav, emit)
        except ConnectionError:
            pass  # the caller interrupted, so the browser closed the stream
        except Exception as error:
            print(f"Error: {error}")
            try:
                emit({"type": "error", "text": str(error)})
            except ConnectionError:
                pass


def main() -> None:
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        sys.exit("Set GEMINI_API_KEY first (see README.md).")
    retry = types.HttpRetryOptions(attempts=4)
    web_app.client = genai.Client(http_options=types.HttpOptions(retry_options=retry))
    web_app.serve(Handler)


if __name__ == "__main__":
    main()