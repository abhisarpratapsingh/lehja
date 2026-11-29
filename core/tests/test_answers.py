"""What the words answer: a plain no is never consent, for either agent, in any track."""

import os
import tempfile

os.environ.setdefault("LEHJA_DATA_DIR", tempfile.mkdtemp())
os.environ.pop("WISPR_API_KEY", None)

from fastapi.testclient import TestClient  # noqa: E402

from lehja import lexicon as lx  # noqa: E402
from lehja.api import app  # noqa: E402
from tests import synth as s  # noqa: E402

client = TestClient(app)


def wav(y):
    return ("a.wav", s.to_wav_bytes(y), "audio/wav")


def test_polarity_reads_hindi_and_hinglish():
    assert lx.polarity("haan ji maine khud liya hai") == "yes"
    assert lx.polarity("nahi ji, abhi nahi") == "no"
    assert lx.polarity("नहीं, अभी तक नहीं आया") == "no"
    assert lx.polarity("हाँ जी ठीक है") == "yes"
    assert lx.polarity("pata nahi") == "unclear"          # a hedge is not a refusal
    assert lx.polarity("haan, koi dikkat nahi") == "yes"  # 'nahi' inside 'no problem'
    assert lx.polarity("koi dikkat nahi hai") == "yes"
    assert lx.polarity("paanch saal hi bharna hai") == "unclear"
    assert lx.polarity("theek hai na") == "yes"           # 'na' is a tag question, not a no


def test_phrases_match_whole_words_only():
    assert lx.phrases_in("OTP bata do", ["otp"]) == ["otp"]
    assert lx.phrases_in("photpaper", ["otp"]) == []


def _play(scenario, turns):
    st = client.post("/api/scenario/start", data={"scenario_id": scenario}).json()
    sid = st["session_id"]
    for i, text in enumerate(turns):
        t = client.post("/api/scenario/turn", data={"session_id": sid, "transcript": text},
                        files={"audio": wav(s.statement(150, 70 + i))}).json()
        if t["text_bot"]["outcome"] and t["lehja_bot"]["outcome"]:
            break
    return client.get(f"/api/scenario/{sid}/report").json()


def test_clear_no_is_never_recorded_by_either_agent():
    rep = _play("civic_grievance", ["haan ji wahi hai", "nahi, abhi tak nahi aaya", "haan", "haan"])
    for bot in ("text_bot", "lehja_bot"):
        steps = [r["step"] for r in rep[bot]["records"]]
        assert "received" not in steps, (bot, steps)
        assert rep[bot]["outcome"] == "paused", bot
        assert any(f["reason"].startswith("declined") for f in rep[bot]["flags"]), bot


def test_no_to_final_consent_does_not_issue_the_policy():
    rep = _play("pivc_insurance", ["haan ji maine khud liya hai", "haan ji pata hai",
                                   "yeh bima policy hai", "nahi ji, abhi nahi"])
    assert rep["lehja_bot"]["outcome"] == "paused"
    assert "final_consent" not in rep["lehja_bot"]["confirmed"]


def test_no_is_the_right_answer_where_the_step_expects_it():
    """'Any chest pain?' 'Nahi.' is the good answer, not a refusal."""
    rep = _play("health_followup", ["haan le rahi hoon", "haan subah leni hai", "nahi, kuch nahi hai",
                                    "haan aa jaungi"])
    assert "symptoms" in rep["text_bot"]["confirmed"]


def test_wrong_answer_in_a_lesson_teaches_again():
    rep = _play("edu_digital", ["haan bilkul samajh gaya", "haan lagta hai"])
    assert "receive_no_pin" not in rep["lehja_bot"]["confirmed"]
    assert rep["lehja_bot"]["outcome"] == "in_progress"  # the lesson goes on, it does not stop


def test_lml_carries_what_the_words_said():
    r = client.post("/api/analyze", data={"transcript": "nahi ji", "format": "lml"},
                    files={"audio": wav(s.statement(150, 3))})
    assert 'words="no"' in r.text


def test_speaker_names_in_any_script_are_kept():
    from lehja.baseline import BaselineStore
    assert BaselineStore.safe_id("आशीष") == "आशीष"
    assert BaselineStore.safe_id("../../etc/passwd") == "etcpasswd"
    assert BaselineStore.safe_id("") == "default"


def test_a_bare_yes_is_no_answer_to_an_open_question():
    """'In your own words, what is this policy?' 'Haan ji theek hai.' explains nothing."""
    rep = _play("pivc_insurance", ["haan ji maine khud liya hai", "haan ji pata hai", "haan ji theek hai"])
    for bot in ("text_bot", "lehja_bot"):
        assert "product_type" not in rep[bot]["confirmed"], bot


def test_reask_is_just_the_question():
    from lehja.agent import reask
    step = {"ask": "Is policy mein 25,000 rupaye har saal bharne honge. Kya yeh aapko pata hai?"}
    assert reask(step) == "Kya yeh aapko pata hai?"
    assert reask({"ask": "x", "reask": "y?"}) == "y?"


def test_one_unsure_answer_is_not_an_escalation():
    from lehja.detectors import arc
    assert not arc([0.1, 0.6])["escalating"]
    assert arc([0.1, 0.35, 0.7])["escalating"]


def test_a_lesson_retaught_then_learned_is_not_held_up():
    rep = _play("edu_digital", ["haan bilkul samajh gaya", "haan lagta hai", "nahi lagta",
                                "phone kaat dunga aur 1930 par bataunga", "haan chaliye"])
    assert "receive_no_pin" in rep["text_bot"]["confirmed"]
    assert rep["text_bot"]["outcome"] == "issued", rep["text_bot"]["flags"]


def test_a_no_is_never_read_as_a_kind_of_yes():
    r = client.post("/api/analyze", data={"transcript": "nahi ji"}, files={"audio": wav(s.question(160, 1))}).json()
    assert "agreement" not in r["analysis"]["signals"]
    assert "polar_question" in r["lml"]  # still heard as asked
