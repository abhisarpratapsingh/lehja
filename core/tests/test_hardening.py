"""Hosted-safety checks: scenario ids stay inside scenarios/, voice profiles are not saved or listed
on a hosted server, and over-long audio is refused before it is analysed."""

import os
import tempfile

import numpy as np
import pytest

os.environ.setdefault("LEHJA_DATA_DIR", tempfile.mkdtemp())

from fastapi.testclient import TestClient  # noqa: E402

from lehja import api  # noqa: E402
from lehja.agent import load_scenario  # noqa: E402
from lehja.audio import AudioTooLong, decode  # noqa: E402
from tests import synth as s  # noqa: E402

client = TestClient(api.app)


def wav(y):
    return ("a.wav", s.to_wav_bytes(y), "audio/wav")


@pytest.mark.parametrize("sid", ["../agent", "../../core/requirements", "..\\agent", "/etc/passwd",
                                 "pivc_insurance/../pivc_insurance", "PIVC_INSURANCE", "", "a" * 200])
def test_scenario_id_outside_folder_is_refused(sid):
    with pytest.raises(KeyError):
        load_scenario(sid)
    if sid:                                                        # empty falls back to the default call
        assert client.post("/api/scenario/start", data={"scenario_id": sid}).status_code in (404, 422)


def test_known_scenarios_still_load():
    for sid in ("pivc_insurance", "civic_grievance", "health_followup", "edu_digital", "biz_khata"):
        assert load_scenario(sid)["track_name"]


def _calibrate(name):
    files = {k: wav(y) for k, y in (("neutral", s.statement(150, seed=1)), ("question", s.question(150, seed=2)),
                                    ("emphasis", s.statement(150, seed=3)), ("free", s.fluent(150, seed=4)))}
    return client.post("/api/calibrate", data={"speaker_id": name}, files=files)


def test_hosted_server_keeps_no_profiles(monkeypatch):
    monkeypatch.setenv("LEHJA_SERVER_PROFILES", "off")
    r = _calibrate("hosted_person")
    assert r.status_code == 200 and r.json()["baseline"]          # the caller still gets the profile
    assert not any("hosted_person" in fn for fn in (os.listdir(api.store.root) if os.path.isdir(api.store.root) else []))
    assert "hosted_person" not in (api.store.list() or [])
    assert client.get("/api/speakers").json() == []
    assert client.get("/api/health").json()["speakers"] == 0


def test_keys_or_vercel_turn_profiles_off(monkeypatch):
    monkeypatch.delenv("LEHJA_SERVER_PROFILES", raising=False)
    monkeypatch.setenv("LEHJA_API_KEYS", "app:secret-key-for-test")
    assert api.server_profiles() is False
    monkeypatch.delenv("LEHJA_API_KEYS")
    monkeypatch.setenv("VERCEL", "1")
    assert api.server_profiles() is False
    monkeypatch.delenv("VERCEL")
    assert api.server_profiles() is True                           # self-hosted default


def test_self_hosted_still_saves_and_lists(monkeypatch):
    monkeypatch.setenv("LEHJA_SERVER_PROFILES", "on")
    assert _calibrate("local_person").status_code == 200
    assert any(p["speaker_id"] == "local_person" for p in client.get("/api/speakers").json())


def test_long_audio_refused_before_analysis():
    long = np.tile(s.statement(140), int(np.ceil(16000 * 70 / len(s.statement(140)))))[: 16000 * 70]
    data = s.to_wav_bytes(long)
    with pytest.raises(AudioTooLong):
        decode(data, max_seconds=60)
    r = client.post("/api/analyze", files={"audio": ("long.wav", data, "audio/wav")}, data={"transcript": "haan"})
    assert r.status_code == 413 and "too long" in r.json()["detail"]


def test_normal_turn_unaffected():
    r = client.post("/api/analyze", files={"audio": wav(s.question(140))}, data={"transcript": "paanch saal hi bharna hai"})
    assert r.status_code == 200 and "polar_question" in r.json()["lml"]
