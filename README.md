# VaaniDesk: a voice AI receptionist

Create a receptionist for a business, upload its documents, and talk to it in English
or Hindi. It books appointments, answers questions and summarises each call.

## What it does
- **Voice pipeline:** speech to text, LLM, text to speech, with replies sent sentence by sentence
- **Hands-free calls:** detects when you start and stop speaking, and lets you interrupt
- **Tools:** checks slots, books, cancels and reschedules
- **RAG:** answers from uploaded PDF or text files
- **Call history:** transcripts, reply times, analytics and a JSON summary per call
- **Evaluation:** fixed test questions with automatic checks

## How a turn works
    Browser mic -> voice activity detection -> WAV
      -> Gemini (speech to text)
      -> document search (embeddings + cosine similarity in NumPy)
      -> Gemini (reply, may call booking tools) -> SQLite
      -> edge-tts (speech) -> browser

## Design decisions
| Decision | Reason |
| --- | --- |
| Code, not the model, confirms bookings | The model once said "booked" without saving |
| A unique constraint on day and time | The database itself blocks double booking |
| No vector database | A few hundred passages are quick to compare in NumPy |
| Call summaries use a fixed schema | The result is validated before it is saved |
| Fixed rules in evaluation | Repeatable and free; no second model as judge |

## Run on your computer
Needs Python 3.10 or newer and a free key from https://aistudio.google.com/apikey.

    python -m venv .venv
    .venv\Scripts\activate              # Linux or Mac: source .venv/bin/activate
    pip install -r requirements.txt
    $env:GEMINI_API_KEY="your_key"      # Linux or Mac: export GEMINI_API_KEY=your_key
    python studio.py

Open http://localhost:8000 and use earphones.

## Run with Docker
Install Docker Desktop and start it, then in PowerShell:

    $env:GEMINI_API_KEY="your_key"
    $env:APP_PASSWORD="a-long-password-here"
    docker compose up --build

Open http://localhost:8000. The browser asks for a user name (anything) and the password.
Stop with Ctrl+C. Data is kept in a Docker volume, separate from `vaanidesk.db` in this folder.

## Share a temporary demo link
A Cloudflare quick tunnel gives an HTTPS address for the app on your computer, without an
account. The browser needs HTTPS to use the microphone from another device.

1. Start the app with `APP_PASSWORD` set.
2. Install `cloudflared` (Windows: `winget install Cloudflare.cloudflared`).
3. In a second window: `cloudflared tunnel --url http://localhost:8000 --http-host-header localhost:8000`
4. Share the printed `trycloudflare.com` address and the password. Close the window to stop.

## Settings
| Variable | Default | Meaning |
| --- | --- | --- |
| `GEMINI_API_KEY` | none | Required |
| `APP_PASSWORD` | empty | Login password; required (12+ characters) when `HOST` is not local |
| `DAILY_LIMIT` | 200 | POST requests allowed per day |
| `HOST`, `PORT` | 127.0.0.1, 8000 | Where the server listens |
| `ALLOWED_HOSTS` | empty | Extra host names, comma separated, for a hosted site |
| `DATA_DIR` | project folder | Where the database is kept |
| `GEMINI_MODEL`, `TTS_VOICE` | see `voice_agent.py` | Model and English voice |

## Tests and evaluation
    pip install pytest
    pytest -q              # offline, no key needed
    python evaluate.py     # real model, uses your free quota

Last evaluation run (1 January 2027): 10 of 10 passed, 2.04 s average for search and reply.

## Files
| File | Purpose |
| --- | --- |
| `studio.py`, `studio.html` | Main app: agents, calls, history |
| `voice_agent.py` | Speech to text, reply, text to speech |
| `booking.py` | Booking rules and tools |
| `db.py` | SQLite tables and queries |
| `rag.py` | Document passages, embeddings, search |
| `summary.py` | JSON call summary |
| `evaluate.py`, `eval_cases.json` | Evaluation |
| `web_app.py`, `realtime_app.py` | Server code, password and limits |

## Limits
- One caller at a time; this is a demo, not a production system.
- Replies take several seconds on free services; speech to text is the slowest part.
- Free quotas are small, and Google may use free-tier content, so use sample data only.
- edge-tts is an unofficial client and can stop working.
- Never put your API key in the code or in a Docker image.