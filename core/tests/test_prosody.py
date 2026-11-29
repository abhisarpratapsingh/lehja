"""Fifth pass: the extra measurements and the multi-cue question and flat detectors.

Generated voices with known answers. Each case was a measured weak spot before this pass:
a question rising only 1 semitone was missed without calibration, and "flat" fired on plain
statements from deep voices.
"""

import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "bench"))

from lehja.audio import normalise, trim_edges  # noqa: E402
from lehja.baseline import Baseline  # noqa: E402
from lehja.detectors import analyze  # noqa: E402
from lehja.features import extract  # noqa: E402
from tests import synth as s  # noqa: E402

SR = 16000


def utter(f0, end_st, rate=4.5, seed=3):
    tail = f0 * 0.95 * 2 ** (end_st / 12)
    return s.join(s.silence(0.25, seed), s.phrase(1.8, f0 * 1.04, f0 * 0.95, syl_rate=rate, tail=0.35,
                                                   f0_tail_end=tail, seed=seed), s.silence(0.25, seed + 1))


def run(y, words="paise aa gaye"):
    y, sr = normalise(trim_edges(y, SR), SR)
    return analyze(extract(y, sr), Baseline(), words)


@pytest.mark.parametrize("f0", [85, 140, 220, 300])
def test_a_one_semitone_question_is_heard_without_calibration(f0):
    a = run(utter(f0, 1.0))
    assert a.signals["question"].label == "polar_question", a.signals["question"].why
    assert a.features["final_resid"] > 0.5      # it breaks above the sentence's own line


@pytest.mark.parametrize("f0", [85, 220])
@pytest.mark.parametrize("end", [0.0, -0.8])
def test_a_level_or_slightly_falling_end_is_a_statement(f0, end):
    a = run(utter(f0, end))
    assert a.signals["question"].label == "statement"
    assert a.signals["question"].p < 0.4


def test_a_rise_that_falls_back_is_still_a_question():
    f0 = 160
    y = s.join(s.silence(0.25), s.phrase(1.5, f0 * 1.03, f0 * 0.95, tail=0.3, f0_tail_end=f0 * 1.25, seed=4),
               s.phrase(0.15, f0 * 1.25, f0 * 1.12, seed=5), s.silence(0.25))
    a = run(y)
    assert a.features["tail_rise"] >= 2.0
    assert a.signals["question"].label == "polar_question"


@pytest.mark.parametrize("f0", [85, 110])
def test_a_deep_voice_saying_something_plainly_is_not_flat(f0):
    a = run(utter(f0, -1.5))
    assert a.get("flat") < 0.5, a.z


@pytest.mark.parametrize("f0", [85, 180, 260])
def test_a_drained_voice_is_flat_at_any_pitch(f0):
    a = run(s.resigned(f0, 1), "theek hoon")
    assert a.signals["flat"].label == "flat_resigned"
    assert any("slow" in w for w in a.signals["flat"].why)


def test_new_measurements_are_present_finite_and_plausible():
    y, sr = normalise(trim_edges(s.statement(150), SR), SR)
    f = extract(y, sr).summary()
    for k in ("hnr", "cpps", "spectral_tilt", "final_db_delta", "decl_slope", "final_resid",
              "tail_rise", "creak_end", "npvi", "f0_sd_body"):
        assert k in f and np.isfinite(f[k]), k
    assert f["hnr"] > 10 and f["cpps"] > 5          # a clean harmonic voice
    assert f["decl_slope"] < 0                     # speech drifts down
    assert 0 <= f["creak_end"] <= 1


def test_noise_lowers_voice_clarity():
    rng = np.random.default_rng(0)
    clean = s.statement(150)
    noisy = clean + rng.standard_normal(len(clean)).astype(np.float32) * 0.05
    fc = extract(*normalise(trim_edges(clean, SR), SR))
    fn = extract(*normalise(trim_edges(noisy, SR), SR))
    assert fn.hnr < fc.hnr and fn.cpps < fc.cpps


def test_measuring_a_turn_fits_the_latency_budget():
    y, sr = normalise(trim_edges(utter(140, 2.0), SR), SR)   # about 2.3 s of audio
    extract(y, sr)                                         # warm up Praat
    t0 = time.perf_counter()
    analyze(extract(y, sr), Baseline(), "paise aa gaye")
    assert time.perf_counter() - t0 < 0.8                  # budget: see docs, measured ~0.2 s
