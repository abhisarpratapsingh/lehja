"""Voice input: takes are checked before they are trusted, and edge silence is trimmed."""

import os
import tempfile

os.environ.setdefault("LEHJA_DATA_DIR", tempfile.mkdtemp())
os.environ.pop("WISPR_API_KEY", None)

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from lehja.api import app  # noqa: E402
from lehja.audio import level_stats, trim_edges  # noqa: E402
from lehja.detectors import Analysis, Signal  # noqa: E402
from lehja.reflex import Reflex  # noqa: E402
from tests import synth as s  # noqa: E402

client = TestClient(app)


def check(y, kind):
    return client.post("/api/check", data={"kind": kind}, files={"audio": ("a.wav", s.to_wav_bytes(y), "audio/wav")}).json()


def codes(r):
    return {i["code"] for i in r["issues"]}


def test_a_good_question_take_passes():
    r = check(s.question(160, 1), "question")
    assert r["ok"], r["issues"]
    assert 130 < r["stats"]["pitch_hz"] < 200


def test_a_question_that_does_not_rise_is_sent_back():
    r = check(s.statement(160, 1), "question")
    assert not r["ok"] and "no_rise" in codes(r)


def test_a_whisper_quiet_take_is_sent_back():
    r = check(s.statement(160, 2) * 0.004, "neutral")
    assert not r["ok"] and "too_quiet" in codes(r)


def test_a_clipped_take_is_sent_back():
    y = np.clip(s.statement(160, 3) * 6, -1, 1)
    r = check(y, "neutral")
    assert not r["ok"] and "clipping" in codes(r)


def test_short_free_speech_is_sent_back():
    r = check(s.statement(160, 4), "free")
    assert not r["ok"] and "too_short" in codes(r)


def test_edge_silence_is_trimmed_but_inner_pauses_kept():
    y = s.join(s.silence(1.5), s.statement(150, 1), s.silence(0.6), s.statement(150, 2), s.silence(1.5))
    t = trim_edges(y)
    # speech runs from the first phrase to the last: 1.6 + 0.2 + 0.2 + 0.6 + 0.2 + 0.2 + 1.6 = 4.2 s,
    # plus a 0.25 s margin each side. The 1.0 s of quiet in the middle is kept.
    assert 4.5 * s.SR <= len(t) <= 4.9 * s.SR, len(t) / s.SR


def test_level_stats_measure_before_normalising():
    loud, quiet = level_stats(s.statement(150, 1)), level_stats(s.statement(150, 1) * 0.05)
    assert loud["speech_dbfs"] - quiet["speech_dbfs"] > 20


def test_analysis_reports_take_quality():
    r = client.post("/api/analyze", data={"transcript": "paise aa gaye"},
                    files={"audio": ("a.wav", s.to_wav_bytes(s.question(160, 1)), "audio/wav")}).json()
    assert "take" in r and "issues" in r["take"]


def test_a_drained_answer_is_checked_not_written_down():
    a = Analysis("ok", "session", "nahi theek hoon",
                 {"flat": Signal("flat", 0.8, "flat_resigned"), "question": Signal("question", 0.1, "statement")},
                 [], -1.5, {}, {})
    d = Reflex().decide(a)
    assert "confirm_understanding" in d.actions and "reassure" in d.actions


def test_a_steady_hum_with_no_room_around_it_reads_as_noisy_but_clean_speech_does_not():
    clean = check(s.join(s.silence(0.5), s.statement(150, 5), s.silence(0.5)), "neutral")
    assert "noisy" not in codes(clean), clean["issues"]
    rng = np.random.default_rng(1)
    noisy = s.statement(150, 5) + (0.08 * rng.standard_normal(len(s.statement(150, 5)))).astype(np.float32)
    assert "noisy" in codes(check(noisy, "neutral"))
