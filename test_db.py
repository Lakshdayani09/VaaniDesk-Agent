"""Offline tests for the database layer."""
import sqlite3
from datetime import datetime

import pytest

from db import Database, SqlClinic

NOW = lambda: datetime(2026, 12, 26, 12, 0)
AGENT = {"id": "a1", "name": "Asha", "business": "Demo", "greeting": "Hi",
         "instructions": "", "facts": ""}


def make(tmp_path):
    database = Database(tmp_path / "t.db")
    database.save_agent(AGENT)
    return database


def test_booking_is_stored_and_double_booking_blocked(tmp_path):
    database = make(tmp_path)
    clinic = SqlClinic(database, "a1", now=NOW)
    clinic.new_turn()
    clinic.propose_booking("Test", "9999999999", "2026-12-28", "10:00")
    clinic.new_turn()
    assert clinic.confirm_booking()["status"] == "saved"
    assert "10:00" not in clinic.check_slots("2026-12-28")["free_times"]
    row = clinic._load()[0]
    with pytest.raises(sqlite3.IntegrityError):
        clinic._save([row, row])
    assert clinic._load() == [row]  # the failed transaction changed nothing


def test_analytics(tmp_path):
    database = make(tmp_path)
    call = {"id": "c1", "agent_id": "a1", "started": "2026-12-30 09:00",
            "outcome": "Booked", "turns": [{"you": "a", "agent": "b", "seconds": 2.0},
                                           {"you": "c", "agent": "d", "seconds": 6.0}]}
    database.save_call(call)
    database.save_call(call)  # saving again must not duplicate
    result = database.analytics()
    assert result["by_agent"][0]["turns"] == 2
    assert result["by_agent"][0]["avg_seconds"] == 4.0
    assert result["slowest"][0]["you"] == "c"