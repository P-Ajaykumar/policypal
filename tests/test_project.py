import io
import json
import urllib.error
import urllib.request

import pytest
from fastapi.testclient import TestClient

from answer import ask, chunks, meta
from app.api import app

client = TestClient(app)


def test_every_document_is_indexed():
    assert {c["doc"] for c in chunks} == set(meta)


def test_answer_has_sources_and_right_page():
    r = client.post("/ask", json={"question": "I received a credit card I never asked for"}).json()
    assert r["answered"] and r["sources"][0]["page"] == 1 and "[1]" in r["answer"]


def test_off_topic_is_refused():
    assert not ask("What is the weather in Chennai?")["answered"]


def test_superseded_document_warns():
    r = ask("How often must periodic KYC updation be done for high risk customers?")
    assert any("replaced" in w for w in r["warnings"])


Q = "Can I change the billing cycle date of my credit card?"


@pytest.fixture(autouse=True)
def no_real_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


def test_gemini_receives_key_and_passages(monkeypatch):
    seen = {}

    def fake(request, timeout):
        seen["request"] = request
        reply = {"candidates": [{"content": {"parts": [{"text": "stub [1]"}]}}]}
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    r = ask(Q)
    assert r["mode"] == "gemini" and r["answer"] == "stub [1]"
    assert seen["request"].get_header("X-goog-api-key") == "test-key"
    assert b"billing cycle" in seen["request"].data


def test_gemini_failure_falls_back(monkeypatch):
    def fail(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 429, "rate limit", None, None)

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(urllib.request, "urlopen", fail)
    r = ask(Q)
    assert r["mode"] == "extractive" and any("429" in w for w in r["warnings"])


def test_home_page_and_validation():
    assert "PolicyPal" in client.get("/").text
    assert client.post("/ask", json={"question": ""}).status_code == 422
