"""End-to-end: calibrate a speaker, then play the insurance verification call."""

import os
import tempfile

os.environ["LEHJA_DATA_DIR"] = tempfile.mkdtemp()

from fastapi.testclient import TestClient  # noqa: E402

from lehja.api import app  # noqa: E402
from tests import synth as s  # noqa: E402

client = TestClient(app)


def wav(y):
    return ("a.wav", s.to_wav_bytes(y), "audio/wav")


def test_health_and_home():
    assert client.get("/api/health").json()["ok"]
    assert client.get("/api/calibration/prompts").status_code == 200


def calibrate_dadi():
    emph = s.join(s.silence(0.2), s.phrase(0.8, 200, 195, seed=12), s.phrase(0.5, 260, 240, seed=13),
                  s.phrase(0.8, 200, 185, loud=0.6, seed=14), s.silence(0.2))
    r = client.post("/api/calibrate", data={"speaker_id": "kamla"}, files={
        "neutral": wav(s.statement(200, 10)), "question": wav(s.question(200, 11)),
        "emphasis": wav(emph), "free": wav(s.free_speech(200, 15))})
    assert r.status_code == 200, r.text
    return r.json()


def test_calibrate_and_analyze():
    card = calibrate_dadi()["card"]
    assert 180 < card["pitch_hz"] < 220
    r = client.post("/api/analyze", data={"transcript": "paanch saal hi bharna hai", "speaker_id": "kamla"},
                    files={"audio": wav(s.question(200, 3))}).json()
    assert "<polar_question" in r["lml"]
    assert "answer_as_question" in r["decision"]["actions"]


def test_full_verification_call_diverges():
    calibrate_dadi()
    start = client.post("/api/scenario/start", data={"scenario_id": "pivc_insurance",
                                                     "speaker_id": "kamla"}).json()
    sid = start["session_id"]
    assert start["baseline"] == "personal"
    turns = [
        (s.hesitant(200, 40), "haan maine hi liya hai"),          # reluctant yes
        (s.fluent(200, 46), "haan ji maine khud liya hai"),        # clear yes once reassured
        (s.question(200, 41), "paanch saal hi bharna hai"),        # question that reads as a statement
        (s.two_speakers(42), "bhaiya ne bola fd jaisa hai"),       # coached + risk words
        (s.fluent(200, 43), "haan theek hai"),
        (s.fluent(200, 44), "haan theek hai"),
        (s.fluent(200, 45), "haan theek hai"),
    ]
    last = None
    for y, text in turns:
        r = client.post("/api/scenario/turn", data={"session_id": sid, "transcript": text},
                        files={"audio": wav(y)})
        assert r.status_code == 200, r.text
        last = r.json()
        print(text, "| TEXT:", last["text_bot"]["reply"], "| LEHJA:", last["lehja_bot"]["reply"])
    rep = client.get(f"/api/scenario/{sid}/report").json()
    print(rep["text_bot"], rep["lehja_bot"])
    reasons = " ".join(f["reason"] for f in rep["lehja_bot"]["flags"])
    assert "asked instead of confirming" in reasons
    assert "possible coaching" in reasons
    assert rep["lehja_bot"]["outcome"] in ("paused", "in_progress")
    assert len(rep["evidence"]) >= 3
    # The core finding: the transcript-only agent recorded the premium term from a question.
    asked = [r for r in rep["text_bot"]["records"] if "she was asking, not confirming" in r["caveats"]]
    assert asked and asked[0]["words"] == "paanch saal hi bharna hai"
    assert all(not r["caveats"] for r in rep["lehja_bot"]["records"])
    # evidence clip for the second voice
    ev = [e for e in rep["evidence"] if "second_voice" in e["signals"]][0]
    a, b = ev["signals"]["second_voice"]["spans"][0]
    clip = client.get(f"/api/clip/{sid}/{ev['turn']}", params={"start": a, "end": b})
    assert clip.status_code == 200 and clip.headers["content-type"] == "audio/wav"


def test_first_turns_without_enrollment_use_population_then_session():
    sid = client.post("/api/scenario/start", data={"scenario_id": "pivc_insurance"}).json()["session_id"]
    levels = []
    for i in range(4):
        r = client.post("/api/scenario/turn", data={"session_id": sid, "transcript": "haan ji"},
                        files={"audio": wav(s.fluent(140, 60 + i))}).json()
        levels.append(r["analysis"]["baseline_level"])
    assert levels[0] == "population" and levels[-1] == "session"
