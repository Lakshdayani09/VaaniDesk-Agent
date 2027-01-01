"""Offline tests for the password and daily limit."""
import base64

import web_app


def login(password):
    return "Basic " + base64.b64encode(f"me:{password}".encode()).decode()


def test_password(monkeypatch):
    monkeypatch.setattr(web_app, "PASSWORD", "correct-horse-battery")
    assert web_app.password_ok(login("correct-horse-battery"))
    for header in ("", "Basic ???", "Bearer x", login("wrong"), login("ग़लत")):
        assert not web_app.password_ok(header)


def test_daily_limit(monkeypatch):
    monkeypatch.setattr(web_app, "DAILY_LIMIT", 2)
    web_app.used.update(day=None, count=0)
    assert [web_app.within_limit() for _ in range(3)] == [True, True, False]
    web_app.used.update(day=None, count=0)