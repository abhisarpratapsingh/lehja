"""HTTP API and web app server. Runs fully offline, no keys needed."""

from __future__ import annotations

import io
import json
import os
import threading

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles

from . import __version__
import time

from . import access, stt, voices
from .adapters import wispr
from .agent import Session, is_calm, list_scenarios, load_scenario, opening, report, take_turn
from .audio import TARGET_SR, decode, level_stats, normalise, trim_edges, AudioTooLong
from .quality import assess
from .baseline import Baseline, BaselineStore, calibrate
from .detectors import analyze
from .features import extract
from .lml import llm_hint, to_emotionml, to_lml
from .reflex import Reflex

DATA_DIR = os.environ.get("LEHJA_DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data"))
WEB_DIR = os.environ.get("LEHJA_WEB_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "web"))
BENCH_RESULTS = os.environ.get("LEHJA_BENCH_RESULTS",
                               os.path.join(os.path.dirname(__file__), "..", "..", "bench", "results.json"))

CALIBRATION_PROMPTS = [
    {"id": "neutral", "say": "Aaj mausam accha hai aur main ghar par hoon.",
     "why": "Your resting pitch, pace and loudness, and how your statements end."},
    {"id": "question", "say": "Kya aap kal subah aa rahe hain?",
     "why": "How far your own voice rises on a question, so lehja hears questions that have no question word."},
    {"id": "emphasis", "say": "Mujhe yeh kaam AAJ HI khatam karna hai.",
     "why": "How far your voice climbs when you stress a word."},
    {"id": "free", "say": "Apne din ke baare mein 15 second boliye.",
     "why": "Your natural pauses and rhythm, so a slow speaker is never called hesitant."},
]

CAL_NAMES = {"neutral": "the calm line", "question": "the question", "emphasis": "the stressed word",
             "free": "free speech"}

# Load the optional voiceprint model off the request path (no-op on Vercel, where it is absent).
threading.Thread(target=voices.available, daemon=True).start()

app = FastAPI(title="Lehja", version=__version__,
              description="The listening layer for voice AI: how it was said, not just what.")
store = BaselineStore(os.path.join(DATA_DIR, "baselines"))
reflex = Reflex()
sessions: dict[str, Session] = {}


MAX_UPLOAD = 20 * 1024 * 1024  # about 10 minutes of 16 kHz WAV; far more than one turn
MAX_STREAM_SECONDS = 60  # one streamed utterance; a turn is a few seconds
MAX_STREAM_BYTES = MAX_STREAM_SECONDS * 16000 * 2  # 16 kHz PCM16, about 1.9 MB
MAX_SESSIONS = 300  # oldest calls are forgotten first, so a public demo cannot fill memory
MAX_AUDIO_SECONDS = 60  # one uploaded turn or calibration line; checked before any analysis


def server_profiles() -> bool:
    """Save and list voice profiles on this server? Yes when self-hosted (Docker, no keys). Off on a
    hosted deployment (LEHJA_API_KEYS set, or Vercel), where the profile stays on the caller's
    device and travels with each request as `baseline`. LEHJA_SERVER_PROFILES=on|off overrides."""
    v = os.environ.get("LEHJA_SERVER_PROFILES", "").strip().lower()
    if v in ("on", "1", "true", "yes"):
        return True
    if v in ("off", "0", "false", "no"):
        return False
    return not (os.environ.get("LEHJA_API_KEYS", "").strip() or os.environ.get("VERCEL"))


def _remember(s: Session) -> None:
    sessions[s.id] = s
    while len(sessions) > MAX_SESSIONS:
        sessions.pop(next(iter(sessions)))


def _base(speaker_id: str = "", baseline: str = "") -> Baseline | None:
    """The speaker's own baseline: sent by the client (it keeps the profile on the device),
    or saved on this server under speaker_id (self-hosted). None means learn as we go."""
    if baseline:
        try:
            b = Baseline.from_dict(json.loads(baseline))
            b.level = "personal"
            float(b.mean("f0_median"))
            return b
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, "baseline must be the 'baseline' object that /api/calibrate returned") from e
    return store.load(speaker_id) if speaker_id and server_profiles() else None


def _state(state: str) -> Session:
    try:
        return Session.from_state(json.loads(state))
    except KeyError as e:
        raise HTTPException(404, "unknown scenario in call state") from e
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"call state could not be read: {e}") from e


async def _read_audio(f: UploadFile) -> tuple[dict, np.ndarray, int]:
    """Decode, measure the raw recording level, trim edge silence, normalise.
    Returns (levels, audio, sample rate)."""
    raw = await f.read(MAX_UPLOAD + 1)
    if not raw:
        raise HTTPException(400, "empty audio")
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, "audio too long: send one turn at a time")
    try:
        y0, sr = decode(raw, max_seconds=MAX_AUDIO_SECONDS)
    except AudioTooLong as e:
        raise HTTPException(413, f"audio too long ({e}): send one turn of at most {MAX_AUDIO_SECONDS} s") from e
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"could not read audio: {e}") from e
    levels = level_stats(y0, sr)
    y, sr = normalise(trim_edges(y0, sr), sr)
    return levels, y, sr


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "version": __version__, "offline": True,
            "speakers": len(store.list()) if server_profiles() else 0, "sessions": len(sessions)}


@app.post("/api/check")
async def check(audio: UploadFile = File(...), kind: str = Form("turn")) -> dict:
    """Is this take good enough to measure a voice from? Used line by line during calibration,
    so a bad take is redone at once instead of quietly spoiling the baseline."""
    levels, y, sr = await _read_audio(audio)
    return assess(levels, extract(y, sr), kind if kind in ("neutral", "question", "emphasis", "free") else "turn")


@app.get("/api/calibration/prompts")
def prompts() -> list[dict]:
    return CALIBRATION_PROMPTS


@app.post("/api/calibrate")
async def calibrate_speaker(speaker_id: str = Form(...), neutral: UploadFile = File(...),
                            question: UploadFile = File(...), emphasis: UploadFile = File(...),
                            free: UploadFile = File(...)) -> dict:
    speaker_id = BaselineStore.safe_id(speaker_id)
    feats, checks = {}, {}
    for name, up in (("neutral", neutral), ("question", question), ("emphasis", emphasis), ("free", free)):
        levels, y, sr = await _read_audio(up)
        feats[name] = extract(y, sr)
        checks[name] = assess(levels, feats[name], name)
    b = calibrate(feats, speaker_id=speaker_id)
    if server_profiles():
        store.save(b)  # self-hosted only; hosted, the client keeps the returned baseline
    tracks = {k: _track(feats[k], b) for k in ("neutral", "question")}
    warnings = []
    for name, c in checks.items():
        for i in c["issues"]:
            warnings.append(f"{CAL_NAMES[name].capitalize()}: {i['text']}")
    if feats["question"].final_delta <= 0.5:
        warnings.append("lehja is using a typical question tune for you until you record a question that rises.")
    band = [round(b.voiceprint[1], 2), round(b.voiceprint[2], 2)] if b.voiceprint else None
    return {"speaker_id": speaker_id, "baseline": b.to_dict(), "warnings": warnings, "band": band,
            "card": _baseline_card(b), "tracks": tracks}


def _baseline_card(b) -> dict:
    hz = 100 * 2 ** (b.mean("f0_median") / 12)
    return {
        "pitch_hz": round(hz),
        "pace_syllables_per_s": round(b.mean("articulation_rate"), 1),
        "pauses_share": round(b.mean("pause_ratio") * 100),
        "question_rise_semitones": round(b.mean("question_rise"), 1),
        "emphasis_db": round(b.mean("emphasis_db"), 1),
    }


@app.get("/api/speakers")
def speakers() -> list[dict]:
    """Voice profiles saved on this server. Empty on a hosted deployment, where profiles live
    on each caller's device and are never listed to anyone else."""
    out = []
    if not server_profiles():
        return out
    for sid in store.list():
        b = store.load(sid)
        if b:
            band = [round(b.voiceprint[1], 2), round(b.voiceprint[2], 2)] if b.voiceprint else None
            out.append({"speaker_id": sid, "card": _baseline_card(b), "band": band})
    return out


def _words(y: np.ndarray, sr: int, transcript: str) -> tuple[str, str]:
    """Use the host's transcript when given; otherwise a configured speech-to-text provider."""
    if transcript.strip():
        return transcript, "host"
    if not stt.available():
        return "", "none"
    t = stt.transcribe(y, sr)
    return t["text"], t["provider"] or "none"


@app.post("/api/transcribe")
async def transcribe(audio: UploadFile = File(...), lang: str = Form("auto")) -> dict:
    """Words for a take, from the first configured provider (Sarvam, Whisper on Groq, Wispr Flow).
    With no key set this answers at once with provider null and reason "no_provider": the app
    keeps working, and the words come from the browser or the person."""
    if not stt.available():
        return {"text": "", "provider": None, "reason": "no_provider", "providers": stt.status()}
    _, y, sr = await _read_audio(audio)
    out = stt.transcribe(y, sr, lang if lang in ("auto", "hi-IN", "en-IN") else "auto")
    return {**out, "providers": stt.status()}


@app.get("/api/integrations")
def integrations() -> dict:
    return {"transcript_sources": {"host": True, "wispr_flow": wispr.enabled(), "server_stt": stt.status()},
            "outputs": ["json", "lml", "emotionml"],
            "endpoints": {"analyze": "/api/analyze", "wrap": "/api/lml/wrap", "stream": "/ws/listen"}}


@app.post("/api/analyze")
async def analyze_audio(audio: UploadFile = File(...), transcript: str = Form(""),
                        speaker_id: str = Form(""), baseline: str = Form(""),
                        format: str = Form("json")):  # noqa: A002
    base = _base(speaker_id, baseline)
    levels, y, sr = await _read_audio(audio)
    f = extract(y, sr)
    words, source = _words(y, sr, transcript)
    a = analyze(f, base or Baseline(), words)
    if format == "lml":
        return PlainTextResponse(to_lml(a, speaker_id or None), media_type="application/xml")
    if format == "emotionml":
        return PlainTextResponse(to_emotionml(a, audio.filename or "turn.wav"), media_type="application/xml")
    return {"lml": to_lml(a, speaker_id or None), "analysis": a.to_dict(), "transcript_source": source,
            "decision": reflex.decide(a).to_dict(), "pitch_track": _track(f, base), "take": assess(levels, f)}


@app.post("/api/lml/wrap")
async def wrap(audio: UploadFile = File(...), messages: str = Form("[]"), transcript: str = Form(""),
               speaker_id: str = Form(""), baseline: str = Form("")) -> dict:
    """Drop-in middleware for any chat LLM: send your message history and the user's audio,
    get the history back with the new user turn written in LML and the hint in the system prompt."""
    try:
        history = json.loads(messages or "[]")
        assert isinstance(history, list)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, "messages must be a JSON list of {role, content}") from e
    base = _base(speaker_id, baseline)
    _, y, sr = await _read_audio(audio)
    f = extract(y, sr)
    words, source = _words(y, sr, transcript)
    a = analyze(f, base or Baseline(), words)
    hint_line = llm_hint()
    out = [dict(m) for m in history]
    if out and out[0].get("role") == "system":
        if hint_line not in str(out[0].get("content", "")):
            out[0]["content"] = f"{out[0].get('content', '')}\n\n{hint_line}".strip()
    else:
        out.insert(0, {"role": "system", "content": hint_line})
    out.append({"role": "user", "content": to_lml(a, speaker_id or None)})
    return {"messages": out, "decision": reflex.decide(a).to_dict(), "transcript_source": source}


def _track(f, base) -> dict:
    """Downsampled pitch line plus the speaker's normal band, for the live chart."""
    step = 3
    st = f.st[::step]
    band = None
    if base and base.voiceprint:
        band = [base.voiceprint[1], base.voiceprint[2]]
    # loudness at the same moments, 0..1 over the clip's own range (a waveform envelope)
    ts = f.times[::step]
    if f.intensity.size:
        db = np.interp(ts, f.int_times, f.intensity)
        lo, hi = float(np.percentile(f.intensity, 10)), float(np.max(f.intensity))
        amp = np.clip((db - lo) / max(hi - lo, 1e-6), 0, 1)
    else:
        amp = np.zeros_like(ts)
    return {"t": [round(float(x), 2) for x in ts],
            "st": [None if np.isnan(v) else round(float(v), 2) for v in st],
            "amp": [round(float(v), 2) for v in amp],
            "band": band,
            "segments": [[round(s.start, 2), round(s.end, 2)] for s in f.segments]}


@app.get("/api/scenarios")
def scenarios() -> list[dict]:
    return list_scenarios()


@app.post("/api/scenario/start")
def start(scenario_id: str = Form("pivc_insurance"), speaker_id: str = Form(""),
          baseline: str = Form("")) -> dict:
    try:
        sc = load_scenario(scenario_id)
    except KeyError as e:
        raise HTTPException(404, "unknown scenario") from e
    personal = _base(speaker_id, baseline)
    s = Session(scenario=sc, speaker_id=speaker_id or None, personal=personal)
    _remember(s)
    keys = ("id", "title", "track", "track_name", "customer", "seller", "situation", "stakes",
            "outcome_words", "pronoun", "facts")
    steps = [{k: st.get(k) for k in ("id", "label", "ask", "try", "sensitive")} for st in sc["steps"]]
    return {"session_id": s.id, "scenario": {k: sc.get(k) for k in keys} | {"steps": steps},
            "baseline": s.baseline().level, "opening": opening(s), "state": s.to_state()}


@app.post("/api/scenario/turn")
async def turn(audio: UploadFile = File(...), transcript: str = Form(""),
               session_id: str = Form(""), state: str = Form("")) -> dict:
    """One turn of a call. Send `state` (from /start or the last turn) to run statelessly,
    or `session_id` when this server keeps the call in memory (self-hosted)."""
    if state:
        s = _state(state)
    else:
        s = sessions.get(session_id)
        if not s:
            raise HTTPException(404, "unknown session: send the call's state, or start the call again")
    levels, y, sr = await _read_audio(audio)
    f = extract(y, sr)
    words, _ = _words(y, sr, transcript)
    a = analyze(f, s.baseline(), words)
    if not s.personal:
        s.session_base.update(f, calm=is_calm(a))
    t = take_turn(s, a, reflex, _wav(y, sr))
    t["pitch_track"] = _track(f, s.personal)
    t["take"] = assess(levels, f)
    t["state"] = s.to_state()
    t["report"] = report(s)
    if not state:
        _remember(s)
    return t


@app.get("/api/scenario/{session_id}/report")
def get_report(session_id: str) -> dict:
    s = sessions.get(session_id)
    if not s:
        raise HTTPException(404, "unknown session")
    return report(s)


@app.get("/api/clip/{session_id}/{turn_n}")
def clip(session_id: str, turn_n: int, start: float = 0.0, end: float = 0.0) -> Response:
    """Evidence clip: the exact seconds a signal was heard in."""
    s = sessions.get(session_id)
    if not s or turn_n >= len(s.audio):
        raise HTTPException(404, "no such clip")
    y, sr = sf.read(io.BytesIO(s.audio[turn_n]), dtype="float32")
    if end > start:
        y = y[int(max(0, start - 0.2) * sr): int((end + 0.2) * sr)]
    return Response(_wav(y, sr), media_type="audio/wav")


def _wav(y: np.ndarray, sr: int = TARGET_SR) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@app.websocket("/ws/listen")
async def listen(ws: WebSocket, speaker_id: str = "", baseline: str = "") -> None:
    """Streaming: send 16 kHz mono PCM16 frames as binary messages. Every ~0.25 s of audio
    the server answers {"type":"pitch"} with the live pitch in semitones. Send
    {"type":"end","transcript":"..."} to get the full {"type":"result"} for the utterance.
    On a hosted server with keys, pass the key as ?key=... or an Authorization header.
    Rate limits as for the heavy HTTP endpoints (the socket and each "end" count as one call;
    close code 4429 when over). One utterance holds at most MAX_STREAM_SECONDS of audio: past
    that the server sends {"type":"error"} and closes with 1009."""
    gate = access.socket_gate(ws)
    if not gate["ok"]:
        await ws.close(code=gate["code"])
        return
    await ws.accept()
    try:
        base = _base(speaker_id, baseline)
    except HTTPException:
        base = None
    pcm = bytearray()
    sent = 0
    try:
        while True:
            msg = await ws.receive()
            if msg.get("bytes"):
                if len(pcm) + len(msg["bytes"]) > MAX_STREAM_BYTES:
                    await ws.send_json({"type": "error", "message": f"utterance longer than {MAX_STREAM_SECONDS} s: send end sooner"})
                    await ws.close(code=1009)
                    return
                pcm.extend(msg["bytes"])
                n = len(pcm) // 2
                if n - sent >= TARGET_SR // 4:
                    sent = n
                    win = np.frombuffer(bytes(pcm[-2 * int(TARGET_SR * 0.4):]), dtype="<i2").astype(np.float32) / 32768
                    await ws.send_json({"type": "pitch", "t": round(n / TARGET_SR, 2), "st": _live_pitch(win)})
            elif msg.get("text"):
                try:
                    data = json.loads(msg["text"])
                except ValueError:
                    data = None
                if not isinstance(data, dict):
                    await ws.send_json({"type": "error", "message": "text messages must be JSON objects"})
                    continue
                if data.get("type") == "end":
                    spent = access.take_socket(gate)
                    if not spent["ok"]:
                        await ws.send_json({"type": "error", "message": spent["reason"]})
                        await ws.close(code=4429)
                        return
                    y = np.frombuffer(bytes(pcm), dtype="<i2").astype(np.float32) / 32768
                    if len(y) < TARGET_SR // 2:
                        await ws.send_json({"type": "error", "message": "need at least 0.5 s of audio"})
                    else:
                        f = extract(y, TARGET_SR)
                        words, source = _words(y, TARGET_SR, data.get("transcript", ""))
                        a = analyze(f, base or Baseline(), words)
                        await ws.send_json({"type": "result", "lml": to_lml(a, speaker_id or None),
                                            "analysis": a.to_dict(), "decision": reflex.decide(a).to_dict(),
                                            "transcript_source": source})
                    pcm.clear()
                    sent = 0
            elif msg.get("type") == "websocket.disconnect":
                return
    except WebSocketDisconnect:
        return


def _live_pitch(win: np.ndarray) -> float | None:
    """Median pitch of the last window in semitones re 100 Hz, None when unvoiced."""
    import parselmouth  # local import keeps startup light
    if len(win) < 1600 or float(np.max(np.abs(win))) < 0.01:
        return None
    p = parselmouth.Sound(win.astype(np.float64), TARGET_SR).to_pitch(time_step=0.02, pitch_floor=70, pitch_ceiling=500)
    f0 = p.selected_array["frequency"]
    f0 = f0[f0 > 0]
    return round(float(12 * np.log2(np.median(f0) / 100)), 2) if len(f0) else None


@app.get("/api/lml/hint")
def hint() -> dict:
    return {"system_prompt_line": llm_hint()}


@app.get("/api/bench")
def bench() -> JSONResponse:
    if os.path.exists(BENCH_RESULTS):
        with open(BENCH_RESULTS, encoding="utf-8") as fh:
            return JSONResponse(json.load(fh))
    return JSONResponse({"available": False,
                         "message": "No benchmark yet. Record clips and run bench/run_bench.py."})


@app.middleware("http")
async def gate_and_time(request, call_next):
    """Keys and rate limits for the hosted API (see access.py), Server-Timing on every response
    so integrators can see exactly what lehja adds to a turn, and revalidation for the web app's
    plain ES modules so a redeploy is never half-applied from a stale cache."""
    t0 = time.perf_counter()
    d = access.decide(request)
    if not d["ok"]:
        headers = {"WWW-Authenticate": "Bearer"} if d["status"] == 401 else {"Retry-After": str(max(1, round(d.get("retry", 1))))}
        return JSONResponse({"detail": d["reason"]}, status_code=d["status"], headers=headers)
    resp = await call_next(request)
    resp.headers["Server-Timing"] = f"lehja;dur={(time.perf_counter() - t0) * 1000:.1f}"
    if d.get("limit"):
        resp.headers["X-RateLimit-Limit"] = str(d["limit"])
        resp.headers["X-RateLimit-Remaining"] = str(max(0, d.get("remaining", 0)))
    if not request.url.path.startswith(("/api", "/ws", "/docs", "/openapi")):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


if os.path.isdir(WEB_DIR):
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
else:
    @app.get("/")
    def root() -> FileResponse | dict:
        return {"lehja": __version__, "web": "not found", "api": "/docs"}
