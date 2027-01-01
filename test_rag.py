"""Offline tests for document search; a fake embedder stands in for the API."""
from types import SimpleNamespace

import numpy as np
import pytest

import rag
from db import Database, SqlClinic

WORDS = ("parking", "insurance", "crown")
AGENT = {"id": "a1", "name": "Asha", "business": "Demo", "greeting": "Hi",
         "instructions": "", "facts": ""}


def embed_content(model, contents, config):
    vectors = [[t.lower().count(w) + 0.01 for w in WORDS] for t in contents]
    return SimpleNamespace(embeddings=[SimpleNamespace(values=v) for v in vectors])


CLIENT = SimpleNamespace(models=SimpleNamespace(embed_content=embed_content))


def test_chunks_are_small_overlap_and_keep_everything():
    words = [f"w{i}" for i in range(500)]
    chunks = rag.chunk(" ".join(words))
    assert all(len(c) <= rag.CHUNK_CHARS for c in chunks)
    assert {w for c in chunks for w in c.split()} == set(words)  # no word cut
    assert chunks[1].split()[0] in chunks[0].split()


def test_bad_files_are_refused():
    for name, data in (("a.exe", b"x"), ("a.txt", b"  "), ("a.txt", b"x" * 50_000)):
        with pytest.raises(ValueError):
            rag.read_document(name, data)


def test_the_closest_passage_comes_first(tmp_path):
    database = Database(tmp_path / "t.db")
    database.save_agent(AGENT)
    texts = ["Free parking behind.", "No insurance accepted.", "A crown costs 3000."]
    vectors = rag.embed(CLIENT, texts, "RETRIEVAL_DOCUMENT")
    database.save_document("a1", "info.txt", texts, vectors)
    database.save_document("a1", "info.txt", texts, vectors)  # re-upload replaces
    assert database.documents("a1") == [{"source": "info.txt", "passages": 3}]
    clinic = SqlClinic(database, "a1")
    assert clinic.lookup("insurance?") == ""  # no client, no search
    clinic.client = CLIENT
    assert "#2" in (clinic.lookup("Do you take insurance?") and clinic.sources[0])
    database.delete_document("a1", "info.txt")
    assert clinic.lookup("insurance?") == ""


def test_real_sdk_can_run_tools_while_documents_are_on(tmp_path, monkeypatch):
    """Only the network is faked: the SDK copies and calls our tools for real."""
    from google import genai
    from google.genai import types

    import voice_agent as va

    database = Database(tmp_path / "t.db")
    database.save_agent(AGENT)
    client = genai.Client(api_key="fake")
    clinic = SqlClinic(database, "a1")
    clinic.client = client  # holds thread locks, which cannot be copied
    monkeypatch.setattr(va, "clinic", clinic)

    def reply(part):
        content = types.Content(role="model", parts=[part])
        return types.GenerateContentResponse(candidates=[types.Candidate(content=content)])

    call = types.Part(function_call=types.FunctionCall(
        name="propose_booking",
        args={"name": "Test", "phone": "9999999999", "day": "2099-01-05", "time": "10:00"}))
    replies = [reply(call), reply(types.Part(text="Is that correct?"))]
    monkeypatch.setattr(client.models, "_generate_content", lambda **kw: replies.pop(0))
    assert va.think(client, [], "Book me in") == "Is that correct?"
    assert clinic.pending["name"] == "Test"  # the tool changed this object, not a copy