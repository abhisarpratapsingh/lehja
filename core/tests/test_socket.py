"""The streaming socket /ws/listen follows the same rules as the heavy HTTP endpoints:
open with no keys, keyless site pages only under the small per-address budget, a limit on
connections and on utterances, and a cap on how much audio one utterance may hold."""

import json
import os
import tempfile

os.environ.setdefault("LEHJA_DATA_DIR", tempfile.mkdtemp())

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

from lehja import access, api  # noqa: E402
from lehja.api import app  # noqa: E402
from tests import synth as s  # noqa: E402

client = TestClient(app)
PCM = (np.clip(s.question(160, 5), -1, 1) * 32767).astype("<i2").tobytes()


@pytest.fixture(autouse=True)
def fresh_window():
    access.window.hits.clear()
    yield
    access.window.hits.clear()


def utterance(ws) -> dict:
    ws.send_bytes(PCM)
    ws.send_text(json.dumps({"type": "end", "transcript": "paise aa gaye"}))
    while True:
        m = ws.receive_json()
        if m["type"] != "pitch":
            return m


def refused_code(path="/ws/listen", headers=None) -> int:
    with pytest.raises(WebSocketDisconnect) as e:
        with client.websocket_connect(path, headers=headers or {}) as ws:
            ws.receive_json()
    return e.value.code


def test_no_keys_is_open(monkeypatch):
    monkeypatch.delenv("LEHJA_API_KEYS", raising=False)
    monkeypatch.setenv("LEHJA_RATE_DEMO", "0")
    with client.websocket_connect("/ws/listen") as ws:
        assert utterance(ws)["type"] == "result"


def test_keys_needed_unknown_key_refused(monkeypatch):
    monkeypatch.setenv("LEHJA_API_KEYS", "acme:sk_test_123")
    monkeypatch.setenv("LEHJA_SITE_ORIGINS", "https://lehja.example")
    assert refused_code() == 4401
    assert refused_code("/ws/listen?key=wrong") == 4401
    # a wrong key is refused even with the site's Origin, as on HTTP
    assert refused_code("/ws/listen?key=wrong", {"Origin": "https://lehja.example"}) == 4401
    assert refused_code(headers={"Origin": "https://evil.example"}) == 4401
    with client.websocket_connect("/ws/listen?key=sk_test_123") as ws:
        assert utterance(ws)["type"] == "result"


def test_forged_origin_with_keys_gets_only_the_small_budget(monkeypatch):
    """A script can send the site's Origin. It gets in, but only under the per-address demo
    budget, and changing the Origin or opening new sockets does not buy more."""
    monkeypatch.setenv("LEHJA_API_KEYS", "acme:sk_test_123")
    monkeypatch.setenv("LEHJA_SITE_ORIGINS", "https://lehja.example")
    monkeypatch.setenv("LEHJA_RATE_DEMO", "2")
    monkeypatch.setenv("LEHJA_RATE_KEY", "0")
    site = {"Origin": "https://lehja.example"}
    for _ in range(2):
        with client.websocket_connect("/ws/listen", headers=site):
            pass
    assert refused_code(headers=site) == 4429
    # the key holder has its own budget and is not affected
    with client.websocket_connect("/ws/listen?key=sk_test_123") as ws:
        assert utterance(ws)["type"] == "result"


def test_each_utterance_counts_and_over_budget_closes_4429(monkeypatch):
    monkeypatch.delenv("LEHJA_API_KEYS", raising=False)
    monkeypatch.setenv("LEHJA_RATE_DEMO", "2")   # the connection plus one utterance
    with client.websocket_connect("/ws/listen") as ws:
        assert utterance(ws)["type"] == "result"
        m = utterance(ws)
        assert m["type"] == "error" and "too many" in m["message"]
        with pytest.raises(WebSocketDisconnect) as e:
            ws.receive_json()
        assert e.value.code == 4429
    assert refused_code() == 4429


def test_budget_is_per_address_from_the_trusted_header_only(monkeypatch):
    monkeypatch.delenv("LEHJA_API_KEYS", raising=False)
    monkeypatch.setenv("LEHJA_RATE_DEMO", "1")
    monkeypatch.delenv("LEHJA_IP_HEADER", raising=False)
    with client.websocket_connect("/ws/listen", headers={"X-Forwarded-For": "198.51.100.1"}):
        pass
    # without LEHJA_IP_HEADER a forged forwarded address is ignored: same caller, no budget left
    assert refused_code(headers={"X-Forwarded-For": "198.51.100.2"}) == 4429
    monkeypatch.setenv("LEHJA_IP_HEADER", "x-forwarded-for")
    with client.websocket_connect("/ws/listen", headers={"X-Forwarded-For": "198.51.100.3"}):
        pass


def test_oversized_stream_gets_an_error_and_closes(monkeypatch):
    monkeypatch.delenv("LEHJA_API_KEYS", raising=False)
    monkeypatch.setenv("LEHJA_RATE_DEMO", "0")
    monkeypatch.setattr(api, "MAX_STREAM_BYTES", len(PCM) + 100)
    with client.websocket_connect("/ws/listen") as ws:
        assert utterance(ws)["type"] == "result"      # the buffer is reset after each end
        assert utterance(ws)["type"] == "result"
        ws.send_bytes(PCM)
        ws.send_bytes(b"\0" * 200)                      # past the cap within one utterance
        while True:
            m = ws.receive_json()
            if m["type"] != "pitch":
                break
        assert m["type"] == "error" and "longer than" in m["message"]
        with pytest.raises(WebSocketDisconnect) as e:
            ws.receive_json()
        assert e.value.code == 1009


def test_bad_text_message_is_an_error_not_a_crash(monkeypatch):
    monkeypatch.delenv("LEHJA_API_KEYS", raising=False)
    monkeypatch.setenv("LEHJA_RATE_DEMO", "0")
    with client.websocket_connect("/ws/listen") as ws:
        ws.send_text("not json")
        assert ws.receive_json()["type"] == "error"
        assert utterance(ws)["type"] == "result"
