"""Hosted API protection: keys, the site's own pages, rate limits, timing headers.
With no settings (docker compose up) the API stays open."""

import os
import tempfile

os.environ.setdefault("LEHJA_DATA_DIR", tempfile.mkdtemp())

from fastapi.testclient import TestClient  # noqa: E402

from lehja import access  # noqa: E402
from lehja.api import app  # noqa: E402
from tests import synth as s  # noqa: E402

client = TestClient(app)


def audio():
    return {"audio": ("a.wav", s.to_wav_bytes(s.question(170)), "audio/wav")}


def test_self_hosted_is_open_and_timed(monkeypatch):
    monkeypatch.delenv("LEHJA_API_KEYS", raising=False)
    r = client.post("/api/analyze", files=audio())
    assert r.status_code == 200
    assert r.headers["server-timing"].startswith("lehja;dur=")
    assert client.get("/api/health").status_code == 200


def test_hosted_needs_a_key_from_other_apps(monkeypatch):
    monkeypatch.setenv("LEHJA_API_KEYS", "acme:sk_test_123,beta:sk_test_456")
    monkeypatch.setenv("LEHJA_RATE_KEY", "0")
    assert client.post("/api/analyze", files=audio()).status_code == 401
    assert client.post("/api/analyze", files=audio(), headers={"Authorization": "Bearer wrong"}).status_code == 401
    ok = client.post("/api/analyze", files=audio(), headers={"Authorization": "Bearer sk_test_123"})
    assert ok.status_code == 200 and "analysis" in ok.json()
    assert client.post("/api/analyze", files=audio(), headers={"X-Lehja-Key": "sk_test_456"}).status_code == 200
    # discovery and health stay open, so integrators can check the service without a key
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/integrations").status_code == 200


def test_the_site_itself_works_without_a_key(monkeypatch):
    monkeypatch.setenv("LEHJA_API_KEYS", "acme:sk_test_123")
    monkeypatch.setenv("LEHJA_SITE_ORIGINS", "https://lehja.example")
    monkeypatch.setenv("LEHJA_RATE_DEMO", "0")
    r = client.post("/api/analyze", files=audio(), headers={"Origin": "https://lehja.example"})
    assert r.status_code == 200
    assert client.post("/api/analyze", files=audio(), headers={"Origin": "https://evil.example"}).status_code == 401


def test_rate_limit_answers_429_with_retry_after(monkeypatch):
    monkeypatch.delenv("LEHJA_API_KEYS", raising=False)
    monkeypatch.setenv("LEHJA_RATE_DEMO", "2")
    monkeypatch.setenv("LEHJA_IP_HEADER", "x-forwarded-for")   # as if behind a trusted proxy
    access.window.hits.clear()
    h = {"X-Forwarded-For": "203.0.113.9"}
    codes = [client.post("/api/check", files=audio(), headers=h).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    r = client.post("/api/check", files=audio(), headers=h)
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1
    # another address has its own budget; light endpoints are never limited
    assert client.post("/api/check", files=audio(), headers={"X-Forwarded-For": "203.0.113.10"}).status_code == 200
    assert all(client.get("/api/scenarios", headers=h).status_code == 200 for _ in range(5))
    access.window.hits.clear()


def test_window_frees_slots_after_a_minute():
    w = access.Window()
    assert w.take("x", 1, now=0)[0] and not w.take("x", 1, now=30)[0]
    assert w.take("x", 1, now=61)[0]


def test_a_forged_forwarded_header_does_not_buy_a_fresh_budget(monkeypatch):
    monkeypatch.delenv("LEHJA_API_KEYS", raising=False)
    monkeypatch.delenv("LEHJA_IP_HEADER", raising=False)
    monkeypatch.setenv("LEHJA_RATE_DEMO", "2")
    access.window.hits.clear()
    codes = [client.post("/api/check", files=audio(), headers={"X-Forwarded-For": f"198.51.100.{i}"}).status_code
             for i in range(3)]
    assert codes == [200, 200, 429]     # three "different" addresses, one real caller
    access.window.hits.clear()
