"""Voice agent, one turn at a time: microphone -> STT -> LLM -> TTS -> speaker."""
import asyncio
import io
import logging
import os
import sys
import time

import edge_tts
import numpy as np
import soundfile as sf
from google import genai
from google.genai import types

from booking import Clinic

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
VOICE = os.getenv("TTS_VOICE", "en-IN-NeerjaNeural")  # Hindi: hi-IN-SwaraNeural
MAX_HISTORY = 12  # messages kept as memory (6 turns)
SYSTEM_PROMPT = (
    "You are a friendly receptionist at a demo clinic, speaking on a phone call. "
    "Reply in one or two short sentences of plain spoken language, with no lists, "
    "markdown or emoji. Ask one question at a time. "
    "To book, collect name, phone number, day and time, then call propose_booking "
    "and read the details back. Call confirm_booking only after the caller agrees. "
    "When reading back a booking, also spell the name letter by letter. "
    "Never say something is booked or saved unless confirm_booking returned saved. "
    "The caller may switch between English and Hindi at any time. Reply in the "
    "language of their latest message. Write Hindi in Devanagari script. "
    "You are a woman, so use feminine verb forms in Hindi."
)

clinic = Clinic()
# Hide the SDK's advisory about automatic function calling.
logging.getLogger("google_genai.models").setLevel(logging.ERROR)


def record() -> bytes:
    """Record from the default microphone between two presses of Enter."""
    import sounddevice as sd  # imported here so tests run without audio hardware

    # MIC_DEVICE picks a microphone by its number from check_mic.py.
    device = int(os.environ["MIC_DEVICE"]) if os.getenv("MIC_DEVICE") else None
    info = sd.query_devices(device, "input")
    rate = int(info["default_samplerate"])  # some drivers reject other rates

    input("\nPress Enter and speak...")
    chunks = []
    with sd.InputStream(device=device, samplerate=rate, dtype="int16",
                        channels=min(2, info["max_input_channels"]),
                        callback=lambda data, *_: chunks.append(data.copy())):
        input("Listening. Press Enter when you finish.")
    if not chunks:
        return b""
    audio = np.concatenate(chunks)
    # Keep the louder channel: one side of a laptop mic array can be silent.
    audio = audio[:, np.abs(audio.astype(np.int32)).mean(axis=0).argmax()]
    if len(audio) < rate // 2:  # under half a second: ignore
        return b""
    seconds = len(audio) / rate
    peak = int(np.abs(audio.astype(np.int32)).max()) * 100 // 32768
    print(f"Recorded {seconds:.1f}s, peak volume {peak}%")
    sf.write("last_recording.wav", audio, rate)  # the mic audio before any boost
    if peak < 3:
        print("Almost silent. Check which microphone is selected.")
        return b""
    if peak >= 99:
        print("Too loud, sound may be distorted. Lower the mic volume.")
    elif peak < 30:  # make quiet speech louder, at most 10 times
        loudest = np.abs(audio.astype(np.int32)).max()
        gain = min(10.0, 16000 / loudest)
        audio = (audio * gain).astype(np.int16)
    buffer = io.BytesIO()
    sf.write(buffer, audio, rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def record_with_retry() -> bytes:
    """Bluetooth mics can be briefly unavailable after playback, so try again."""
    for attempt in range(3):
        try:
            return record()
        except Exception as error:
            if attempt == 2:
                raise
            print(f"Mic not ready, retrying... ({error})")
            time.sleep(1)


def speech_to_text(client, wav: bytes) -> str:
    response = client.models.generate_content(
        model=MODEL,
        contents=[
            "Write down exactly the words spoken in this audio, in the language "
            "spoken. Write Hindi words in Devanagari and English words, even short "
            "ones like no or okay, in English letters. Do not translate, correct "
            "or complete sentences. If the words are unclear, reply with nothing.",
            types.Part.from_bytes(data=wav, mime_type="audio/wav"),
        ],
    )
    return (response.text or "").strip()


def message(role: str, text: str) -> types.Content:
    return types.Content(role=role, parts=[types.Part.from_text(text=text)])


def think(client, history: list, user_text: str) -> str:
    clinic.new_turn()
    contents = history + [message("user", user_text)]
    # Decide the reply language in code, so the model does not drift.
    # Hindi only if most words are Hindi: one "या" must not switch an English call.
    words = user_text.split()
    hindi_words = sum(any("\u0900" <= c <= "\u097f" for c in w) for w in words)
    is_hindi = hindi_words * 2 > len(words)
    language = "Hindi in Devanagari script" if is_hindi else "English"
    reply = clinic.answer_yes(user_text, is_hindi)  # code saves, not the model
    if reply is None:
        # "How much is it?" only makes sense with the question before it.
        earlier = [m.parts[0].text for m in history if m.role == "user"][-1:]
        documents = clinic.lookup(" ".join(earlier + [user_text]))
        response = client.models.generate_content(
            model=MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=(f"{SYSTEM_PROMPT}{clinic.context()} "
                                    f"{documents} Reply to this message only in {language}."),
                tools=clinic.tools),
        )
        reply = (response.text or "").strip() or "Sorry, could you say that again?"
        reply = clinic.check_claim(reply, is_hindi)  # never claim an unsaved booking
    # Save the turn only after the call succeeded.
    history.extend([message("user", user_text), message("model", reply)])
    del history[:-MAX_HISTORY]
    return reply


async def synthesize(text: str) -> bytes:
    is_hindi = any("\u0900" <= char <= "\u097f" for char in text)
    voice = "hi-IN-SwaraNeural" if is_hindi else VOICE
    audio = bytearray()
    async for chunk in edge_tts.Communicate(text, voice).stream():
        if chunk["type"] == "audio":
            audio.extend(chunk["data"])
    return bytes(audio)


def text_to_speech(text: str) -> bytes:
    return asyncio.run(synthesize(text))


def play(audio: bytes) -> None:
    import sounddevice as sd

    data, rate = sf.read(io.BytesIO(audio), dtype="float32")
    sd.play(data, rate)
    sd.wait()


def timed(label: str, timings: dict, func, *args):
    start = time.perf_counter()
    result = func(*args)
    timings[label] = time.perf_counter() - start
    return result


def run_turn(client, history: list, wav: bytes) -> None:
    timings = {}
    user_text = timed("STT", timings, speech_to_text, client, wav)
    if not user_text:
        print("I didn't hear any words.")
        return
    print(f"You:   {user_text}")
    reply = timed("LLM", timings, think, client, history, user_text)
    print(f"Agent: {reply}")
    speech = timed("TTS", timings, text_to_speech, reply)
    parts = " | ".join(f"{k} {v:.2f}s" for k, v in timings.items())
    print(f"[{parts} | total {sum(timings.values()):.2f}s]")
    play(speech)


def main() -> None:
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        sys.exit("Set GEMINI_API_KEY first (see README.md).")
    # Retry temporary server errors such as 503 "high demand".
    retry = types.HttpRetryOptions(attempts=4)
    client = genai.Client(http_options=types.HttpOptions(retry_options=retry))
    history = []
    print("Voice agent ready. Press Ctrl+C to quit.")
    while True:
        try:
            wav = record_with_retry()
            if wav:
                run_turn(client, history, wav)
            else:
                print("Nothing sent. Please try again.")
        except (KeyboardInterrupt, EOFError):
            print("\nBye.")
            break
        except Exception as error:  # keep the demo alive (quota, network, device)
            print(f"Error: {error}")


if __name__ == "__main__":
    main()