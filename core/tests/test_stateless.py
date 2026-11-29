"""Serverless: no two requests share memory, so the browser carries the call and the voice."""

import json
import os
import tempfile

os.environ.setdefault("LEHJA_DATA_DIR", tempfile.mkdtemp())
os.environ.pop("WISPR_API_KEY", None)

from fastapi.testclient import TestClient  # noqa: E402

from lehja import api  # noqa: E402
from tests import synth as s  # noqa: E402

client = TestClient(api.app)


def wav(y):
    return ("a.wav", s.to_wav_bytes(y), "audio/wav")


def test_a_whole_call_runs_with_no_server_memory():
    st = client.post("/api/scenario/start", data={"scenario_id": "pivc_insurance"}).json()
    state = json.dumps(st["state"])
    answers = [(s.statement(150, 1), "haan ji maine khud liya hai"), (s.question(150, 2), "paanch saal hi bharna hai")]
    for audio, words in answers:
        api.sessions.clear()                      # a new serverless instance every time
        t = client.post("/api/scenario/turn", data={"state": state, "transcript": words}, files={"audio": wav(audio)}).json()
        state = json.dumps(t["state"])
    rep = t["report"]
    assert [r["step"] for r in rep["text_bot"]["records"]] == ["own_choice", "premium_term"]
    assert [r["step"] for r in rep["lehja_bot"]["records"]] == ["own_choice"]   # she asked; lehja did not log it
    assert len(state) < 20000


def test_the_voice_profile_can_live_on_the_device():
    files = {k: wav(y) for k, y in (("neutral", s.statement(210, 1)), ("question", s.question(210, 2)),
                                    ("emphasis", s.statement(210, 3)), ("free", s.free_speech(210, 4)))}
    cal = client.post("/api/calibrate", data={"speaker_id": "device-only"}, files=files).json()
    r = client.post("/api/analyze", data={"transcript": "paise aa gaye", "baseline": json.dumps(cal["baseline"])},
                    files={"audio": wav(s.question(210, 5))}).json()
    assert r["analysis"]["baseline_level"] == "personal"
    assert len(r["pitch_track"]["amp"]) == len(r["pitch_track"]["t"])


def test_a_damaged_state_or_profile_is_refused_clearly():
    r = client.post("/api/scenario/turn", data={"state": "{not json", "transcript": "haan"}, files={"audio": wav(s.statement())})
    assert r.status_code == 400
    r = client.post("/api/analyze", data={"baseline": "[1,2]"}, files={"audio": wav(s.statement())})
    assert r.status_code == 400
