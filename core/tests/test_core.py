"""Engine tests on synthetic voices with known ground truth."""

import pytest

from lehja.baseline import Baseline, SessionBaseline, calibrate
from lehja.detectors import analyze, arc
from lehja.features import extract
from lehja.lml import to_lml
from lehja.reflex import Reflex
from tests import synth as s

SR = s.SR


def feats(y):
    return extract(y, SR)


@pytest.fixture(scope="module")
def dadi():
    """Personal baseline for a ~200 Hz speaker from the 4 enrollment prompts."""
    return calibrate({
        "neutral": feats(s.statement(base=200, seed=10)),
        "question": feats(s.question(base=200, seed=11)),
        "emphasis": feats(s.join(s.silence(0.2), s.phrase(0.8, 200, 195, seed=12),
                                 s.phrase(0.5, 260, 240, loud=1.0, seed=13),
                                 s.phrase(0.8, 200, 185, loud=0.6, seed=14), s.silence(0.2))),
        "free": feats(s.free_speech(base=200, seed=15)),
    }, speaker_id="dadi")


def test_features_basic():
    f = feats(s.hesitant())
    assert f.n_pauses >= 2
    assert f.pause_ratio > 0.4
    assert feats(s.fluent()).pause_ratio < 0.15


def test_calibration_learns_this_speaker(dadi):
    assert dadi.level == "personal"
    assert dadi.mean("question_rise") > 2.0
    assert dadi.mean("statement_fall") < 0
    assert 9 < dadi.mean("f0_median") < 14  # ~200 Hz = ~12 st re 100 Hz
    assert dadi.voiceprint is not None


def test_question_vs_statement_same_words(dadi):
    q = analyze(feats(s.question(base=200, seed=3)), dadi, "paise aa gaye")
    st = analyze(feats(s.statement(base=200, seed=3)), dadi, "paise aa gaye")
    assert q.signals["question"].label == "polar_question"
    assert q.signals["question"].p > 0.8
    assert st.signals["question"].label == "statement"
    assert st.signals["question"].p < 0.2


def test_question_works_without_enrollment():
    q = analyze(feats(s.question(seed=4)), Baseline(), "paanch saal hi bharna hai")
    assert q.baseline_level == "population"
    assert q.signals["question"].p > 0.6


def test_hesitation(dadi):
    h = analyze(feats(s.hesitant(base=200, seed=5)), dadi, "haan woh matlab")
    f = analyze(feats(s.fluent(base=200, seed=5)), dadi, "haan maine hi liya hai")
    assert h.signals["hesitation"].p > 0.7
    assert f.signals["hesitation"].p < 0.4
    assert h.signals["agreement"].label in ("reluctant", "confused")


def test_second_voice(dadi):
    two = analyze(feats(s.two_speakers(seed=6)), dadi, "haan haan theek hai")
    one = analyze(feats(s.one_speaker_long(base=200, seed=6)), dadi, "haan haan theek hai")
    assert two.signals["second_voice"].p > 0.7
    assert two.signals["second_voice"].spans
    assert one.signals["second_voice"].p < 0.3


def test_too_short_abstains(dadi):
    a = analyze(feats(s.silence(0.5)), dadi, "")
    assert a.quality == "too_short"
    assert a.signals == {}
    assert "<unclear/>" in to_lml(a)


def test_lml_contains_tags(dadi):
    a = analyze(feats(s.question(base=200, seed=7)), dadi, "paanch saal hi bharna hai")
    out = to_lml(a, speaker="dadi")
    assert "<polar_question" in out
    assert 'baseline="personal"' in out


def test_reflex_answers_question_and_flags_coaching(dadi):
    r = Reflex()
    q = analyze(feats(s.question(base=200, seed=8)), dadi, "paanch saal hi bharna hai")
    assert "answer_as_question" in r.decide(q).actions
    two = analyze(feats(s.two_speakers(seed=8)), dadi, "bhaiya ne bola fd jaisa hai")
    d = r.decide(two)
    assert "pause_sensitive_action" in d.actions
    assert "flag_for_review" in d.actions


def test_first_law_rejects_harmful_actions(dadi):
    r = Reflex()
    a = analyze(feats(s.fluent(base=200)), dadi, "theek hai")
    d = r.decide(a, extra=["deny_service", "change_price", "slow_down"])
    assert "deny_service" in d.rejected and "change_price" in d.rejected
    assert "deny_service" not in d.actions
    assert "slow_down" in d.actions


def test_session_baseline_learns_from_calm_turns():
    sb = SessionBaseline()
    assert sb.current().level == "population"
    for i in range(3):
        sb.update(feats(s.fluent(base=200, seed=20 + i)), calm=True)
    assert sb.current().level == "session"


def test_arc_detects_escalation():
    assert arc([0.1, 0.35, 0.7])["escalating"]
    assert not arc([0.5, 0.3, 0.2])["escalating"]


def test_second_voice_does_not_make_main_speaker_look_heated(dadi):
    two = analyze(feats(s.two_speakers(seed=6)), dadi, "haan haan theek hai")
    assert two.signals["heated"].p < 0.5


def test_script_reading_is_relative_to_own_rhythm(dadi):
    rd = analyze(feats(s.reading(base=200, seed=30)), dadi, "haan maine apni marzi se liya hai")
    nat = analyze(feats(s.free_speech(base=200, seed=31)), dadi, "haan maine apni marzi se liya hai")
    assert rd.signals["scripted"].label == "reading"
    assert nat.signals.get("scripted") is None or nat.signals["scripted"].label == "spontaneous"


def test_question_rise_is_not_emphasis(dadi):
    q = analyze(feats(s.question(base=200, seed=3)), dadi, "paise aa gaye")
    assert not any(w.emphasized and w.text == "gaye" for w in q.words)


def test_uncalibrated_normal_speech_is_not_heated():
    """Regression: peak-normalised audio must not read as 'loud' against population defaults."""
    for seed in range(5):
        a = analyze(feats(s.fluent(base=140 + 15 * seed, seed=seed)), Baseline(), "haan ji")
        assert a.signals["heated"].p < 0.5, a.z
