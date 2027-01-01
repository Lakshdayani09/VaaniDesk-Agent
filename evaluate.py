"""Ask the real agent fixed questions, check the answers, and print a score."""
import json
import os
import sys
import tempfile
import time
from datetime import date, timedelta
from pathlib import Path

from google import genai
from google.genai import types

import rag
import studio
import voice_agent as va
from db import Database

HERE = Path(__file__).parent
PAUSE = float(os.getenv("EVAL_PAUSE", "6"))  # seconds between cases, for free limits


def next_day(weekday: int) -> str:
    """The next Monday (0) or Sunday (6) after today, as YYYY-MM-DD."""
    today = date.today()
    return str(today + timedelta(days=(weekday - today.weekday() - 1) % 7 + 1))


def grade(case: dict, reply: str, booked: int) -> list:
    """Return what is wrong with the final answer; an empty list means pass."""
    text = reply.lower().replace(",000", "000").replace("4,500", "4500")
    problems = [f"expected one of {group}" for group in case.get("expect", [])
                if not any(word in text for word in group)]
    problems += [f"must not say {word!r}" for word in case.get("forbid", []) if word in text]
    if "booked" in case and booked != case["booked"]:
        problems.append(f"appointments saved: {booked}, expected {case['booked']}")
    return problems


def run_case(client, case: dict, folder: Path) -> dict:
    """Every case gets an empty database, so no case can affect another."""
    db = Database(folder / "eval.db")
    agent = studio.TEMPLATES[0]
    db.save_agent(agent)
    text = (HERE / "clinic_policies.txt").read_text(encoding="utf-8")
    passages = rag.chunk(text)
    db.save_document(agent["id"], "clinic_policies.txt", passages,
                     rag.embed(client, passages, "RETRIEVAL_DOCUMENT"))
    studio.load_agent(db, agent, client)  # the same setup a real call uses
    history, reply = [], ""
    start = time.perf_counter()
    for turn in case["turns"]:
        turn = turn.replace("{monday}", next_day(0)).replace("{sunday}", next_day(6))
        reply = va.think(client, history, turn)
    seconds = (time.perf_counter() - start) / len(case["turns"])
    booked = len(va.clinic._load())
    return {"name": case["name"], "reply": reply, "seconds": round(seconds, 2),
            "problems": grade(case, reply, booked)}


def main() -> None:
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        sys.exit("Set GEMINI_API_KEY first (see README.md).")
    retry = types.HttpRetryOptions(attempts=4)
    client = genai.Client(http_options=types.HttpOptions(retry_options=retry))
    cases = json.loads((HERE / "eval_cases.json").read_text(encoding="utf-8"))
    results = []
    for number, case in enumerate(cases, 1):
        try:
            with tempfile.TemporaryDirectory() as folder:
                result = run_case(client, case, Path(folder))
        except Exception as error:  # quota or network: not the agent's fault
            result = {"name": case["name"], "error": str(error)[:200]}
        results.append(result)
        status = "ERROR" if "error" in result else "FAIL" if result["problems"] else "PASS"
        print(f"{number:2}. {status:5} {result['name']}")
        if status != "PASS":
            print(f"          reply: {result.get('reply', result.get('error'))}")
            for problem in result.get("problems", []):
                print(f"          {problem}")
        if number < len(cases):
            time.sleep(PAUSE)
    ran = [r for r in results if "error" not in r]
    passed = sum(not r["problems"] for r in ran)
    print(f"\nScore: {passed}/{len(ran)} passed, {len(results) - len(ran)} could not run.")
    if ran:
        print(f"Average time per reply: {sum(r['seconds'] for r in ran) / len(ran):.2f}s")
    (HERE / "eval_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()