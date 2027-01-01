"""Offline test of the pipeline logic. Needs no API key, microphone or network."""
from types import SimpleNamespace

import voice_agent as va


class FakeClient:
    def __init__(self, *replies):
        replies = iter(replies)
        self.models = SimpleNamespace(
            generate_content=lambda **_: SimpleNamespace(text=next(replies)))


def test_turn_runs_all_stages(monkeypatch):
    spoken = []
    monkeypatch.setattr(va, "text_to_speech", lambda text: text.encode())
    monkeypatch.setattr(va, "play", spoken.append)
    history = []
    va.run_turn(FakeClient("I need a dentist", "Sure, which day?"), history, b"wav")
    assert spoken == [b"Sure, which day?"]
    assert [m.role for m in history] == ["user", "model"]


def test_silence_skips_llm(monkeypatch):
    monkeypatch.setattr(va, "play", lambda _: 1 / 0)
    history = []
    va.run_turn(FakeClient(""), history, b"wav")
    assert history == []


def test_history_is_capped():
    history = []
    for i in range(20):
        va.think(FakeClient("ok"), history, str(i))
    assert len(history) == va.MAX_HISTORY and history[0].role == "user"