"""Offline tests for call summaries."""
from types import SimpleNamespace as NS

import pytest
from pydantic import ValidationError

import summary
from db import Database

CALL = {"id": "c1", "agent_id": "a1", "started": "2027-01-01 10:00",
        "outcome": "No change", "turns": [{"you": "Any eye test?", "agent": "Not sure."}]}
GOOD = ('{"caller_name":"","intent":"question","summary":"Asked about eye tests.",'
        '"follow_up_needed":true,"follow_up_reason":"Could not answer."}')


def client(text):
    return NS(models=NS(generate_content=lambda **kw: NS(text=text)))


def test_summary_is_checked_and_stored(tmp_path):
    database = Database(tmp_path / "t.db")
    database.save_agent({"id": "a1", "name": "A", "business": "B", "greeting": "Hi",
                         "instructions": "", "facts": ""})
    database.save_call(CALL)
    assert database.calls()[0]["summary"] is None
    database.save_summary("c1", summary.summarise(client(GOOD), CALL))
    assert database.calls()[0]["summary"]["follow_up_needed"] is True


def test_wrong_shape_is_rejected():
    with pytest.raises(ValidationError):
        summary.summarise(client('{"intent":"pizza"}'), CALL)