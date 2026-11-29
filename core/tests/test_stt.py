"""Server speech to text: optional, never required, never fatal."""

import json
import os
import tempfile

os.environ.setdefault("LEHJA_DATA_DIR", tempfile.mkdtemp())
for k in ("SARVAM_API_KEY", "GROQ_API_KEY", "WISPR_API_KEY", "LEHJA_STT"):
    os.environ.pop(k, None)

from fastapi.testclient import TestClient  # noqa: E402

from lehja import stt  # noqa: E402
from lehja.api import app  # noqa: E402
from tests import synth as s  # noqa: E402

client = TestClient(app)


def wav():
    y = s.statement(base=180)
    return {"audio": ("a.wav", s.to_wav_bytes(y), "audio/wav")}


def test_no_key_means_no_provider_not_an_error():
    r = client.post("/api/transcribe", files=wav()).json()
    assert r["provider"] is None and r["reason"] == "no_provider" and r["text"] == ""
    assert set(r["providers"]) == {"sarvam", "groq", "wispr"} and not any(p["set"] for p in r["providers"].values())
    # keys are named, never shown
    assert all("key" in p and p["key"].endswith("_API_KEY") for p in r["providers"].values())
    # analysis still works with no words and no provider
    a = client.post("/api/analyze", files=wav()).json()
    assert a["transcript_source"] == "none" and "analysis" in a


def test_sarvam_request_shape_and_fallback(monkeypatch):
    sent = []

    def fake_post(url, body, headers, timeout):
        sent.append((url, body, headers))
        if "sarvam" in url:
            raise TimeoutError()
        return {"text": "haan ji, paise aa gaye"}

    monkeypatch.setenv("SARVAM_API_KEY", "test-sarvam")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setattr(stt, "_post", fake_post)
    r = client.post("/api/transcribe", files=wav(), data={"lang": "auto"}).json()
    # Sarvam first, with the code-mixed model and auto language; it timed out, so Groq answered
    url, body, headers = sent[0]
    assert "sarvam" in url and headers["api-subscription-key"] == "test-sarvam"
    for field in (b'name="model"\r\n\r\nsaaras:v4', b'name="mode"\r\n\r\ncodemix', b'name="language_code"\r\n\r\nunknown', b"RIFF"):
        assert field in body
    assert "groq" in sent[1][0] and sent[1][2]["Authorization"] == "Bearer test-groq"
    assert r["provider"] == "groq" and r["text"] == "haan ji, paise aa gaye"
    assert r["tried"] == [{"provider": "sarvam", "error": "TimeoutError"}]


def test_every_provider_failing_costs_only_the_words(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "x")
    monkeypatch.setattr(stt, "_post", lambda *a, **k: (_ for _ in ()).throw(OSError("down")))
    r = client.post("/api/transcribe", files=wav()).json()
    assert r["text"] == "" and r["reason"] == "all_failed"
    a = client.post("/api/analyze", files=wav(), data={"transcript": ""}).json()
    assert "analysis" in a and a["analysis"]["signals"]
    json.dumps(a)
