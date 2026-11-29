"""Every track scenario, the integration surfaces (EmotionML, LLM wrap, streaming)."""

import json
import os
import tempfile
import xml.dom.minidom

os.environ.setdefault("LEHJA_DATA_DIR", tempfile.mkdtemp())
os.environ.pop("WISPR_API_KEY", None)

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from lehja.api import app  # noqa: E402
from tests import synth as s  # noqa: E402

client = TestClient(app)
TRACKS = {"everyday", "civic", "health", "education", "business"}


def wav(y):
    return ("a.wav", s.to_wav_bytes(y), "audio/wav")


def test_one_scenario_per_track_with_guidance():
    sc = client.get("/api/scenarios").json()
    assert {x["track"] for x in sc} == TRACKS
    for x in sc:
        st = client.post("/api/scenario/start", data={"scenario_id": x["id"]}).json()
        assert st["scenario"]["situation"] and st["scenario"]["stakes"]
        assert all(step["try"] and step["label"] for step in st["scenario"]["steps"])


def test_question_turn_is_never_recorded_by_lehja_in_any_track():
    """In every track, a rising 'statement' on the step that has an answer must be answered,
    not filed as understood, by the Lehja agent."""
    for x in client.get("/api/scenarios").json():
        st = client.post("/api/scenario/start", data={"scenario_id": x["id"]}).json()
        sid = st["session_id"]
        steps = st["scenario"]["steps"]
        q_step = next(i for i, step in enumerate(steps) if "question" in " ".join(t["how"] for t in step["try"]))
        words = next(t["say"] for t in steps[q_step]["try"] if "question" in t["how"])
        lehja_recorded = []
        for i in range(len(steps) + 3):
            audio, text = (s.question(150, i), words) if i == q_step else (s.statement(150, 40 + i), "haan ji bilkul theek hai")
            t = client.post("/api/scenario/turn", data={"session_id": sid, "transcript": text},
                            files={"audio": wav(audio)}).json()
            if t["lehja_bot"]["outcome"] and t["text_bot"]["outcome"]:
                break
        rep = client.get(f"/api/scenario/{sid}/report").json()
        lehja_recorded = [r["words"] for r in rep["lehja_bot"]["records"]]
        assert words not in lehja_recorded, (x["id"], lehja_recorded)
        assert rep["track"] == x["track_name"]


def test_emotionml_export_is_valid_xml_with_standard_namespace():
    r = client.post("/api/analyze", data={"transcript": "paise aa gaye", "format": "emotionml"},
                    files={"audio": wav(s.question(160, 2))})
    doc = xml.dom.minidom.parseString(r.text)
    root = doc.documentElement
    assert root.tagName == "emotionml" and root.getAttribute("xmlns") == "http://www.w3.org/2009/10/emotionml"
    assert doc.getElementsByTagName("dimension")[0].getAttribute("name") == "arousal"


def test_lml_format_and_wrap_for_any_llm():
    r = client.post("/api/analyze", data={"transcript": "paise aa gaye", "format": "lml"},
                    files={"audio": wav(s.question(160, 2))})
    assert r.text.startswith("<lml")
    hist = [{"role": "system", "content": "You are a bank helpline."},
            {"role": "assistant", "content": "Namaste, kaise madad karoon?"}]
    w = client.post("/api/lml/wrap", data={"transcript": "paise aa gaye", "messages": json.dumps(hist)},
                    files={"audio": wav(s.question(160, 2))}).json()
    msgs = w["messages"]
    assert msgs[0]["role"] == "system" and "LML" in msgs[0]["content"] and "bank helpline" in msgs[0]["content"]
    assert msgs[-1]["role"] == "user" and msgs[-1]["content"].startswith("<lml")
    assert len(msgs) == 3
    assert client.post("/api/lml/wrap", data={"messages": "not json"},
                       files={"audio": wav(s.statement(160, 1))}).status_code == 400


def test_integrations_report_no_keys_needed():
    i = client.get("/api/integrations").json()
    assert i["transcript_sources"]["host"] is True and i["transcript_sources"]["wispr_flow"] is False


def test_streaming_pitch_then_result():
    y = s.question(160, 5)
    pcm = (np.clip(y, -1, 1) * 32767).astype("<i2").tobytes()
    with client.websocket_connect("/ws/listen") as ws:
        pitches = []
        for i in range(0, len(pcm), 3200):
            ws.send_bytes(pcm[i:i + 3200])
        ws.send_text(json.dumps({"type": "end", "transcript": "paise aa gaye"}))
        while True:
            m = ws.receive_json()
            if m["type"] == "pitch":
                pitches.append(m["st"])
            else:
                break
    assert m["type"] == "result" and "<polar_question" in m["lml"]
    voiced = [p for p in pitches if p is not None]
    assert len(voiced) >= 2 and voiced[-1] > min(voiced) + 0.5  # the final rise shows up live
