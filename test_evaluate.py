"""Offline tests for the evaluation script itself."""
import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace as NS

import evaluate
import test_rag


def test_grading():
    case = {"expect": [["4500"]], "forbid": ["free"], "booked": 0}
    assert evaluate.grade(case, "It costs 4,500 rupees.", 0) == []
    assert len(evaluate.grade(case, "It is free.", 1)) == 3


def test_days_are_in_the_future_on_the_right_weekday():
    for weekday in (0, 6):
        day = date.fromisoformat(evaluate.next_day(weekday))
        assert day > date.today() and day.weekday() == weekday


def test_a_case_runs_through_the_real_pipeline(tmp_path):
    client = NS(models=NS(embed_content=test_rag.embed_content,
                          generate_content=lambda **kw: NS(text="It is 500 rupees.")))
    cases = json.loads(Path("eval_cases.json").read_text(encoding="utf-8"))
    result = evaluate.run_case(client, cases[0], tmp_path)
    assert result["problems"] == []