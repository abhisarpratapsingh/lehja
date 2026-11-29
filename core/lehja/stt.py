"""Optional server speech to text, for the words. Lehja measures the voice itself and never
needs this; it exists so the words box fills itself on browsers that have no working speech
recognition (Firefox, Brave, many in-app browsers, iPhone when Siri dictation is off).

Providers, tried in order, each enabled only by its own key (no key: the app still starts and
reports "no provider", and the browser's own recognition or typing supplies the words):

  sarvam  SARVAM_API_KEY   Sarvam AI saaras:v4, mode=codemix: Hindi words in Devanagari, English
                           words in English, which is how Hinglish is actually spoken. Indian
                           languages and code-mixing are what it is built for.
  groq    GROQ_API_KEY     Whisper large v3 on Groq (OpenAI-compatible). Fast, multilingual.
  wispr   WISPR_API_KEY    Wispr Flow's REST transcription.

LEHJA_STT=sarvam,groq,wispr changes the order or limits the set. Every call returns a dict and
never raises, so a provider outage can only cost the words, never the analysis.
"""

from __future__ import annotations

import io
import json
import os
import time
import urllib.error
import urllib.request
import uuid

import numpy as np
import soundfile as sf

from .adapters import wispr

SARVAM_URL = os.environ.get("SARVAM_STT_URL", "https://api.sarvam.ai/speech-to-text")
GROQ_URL = os.environ.get("GROQ_STT_URL", "https://api.groq.com/openai/v1/audio/transcriptions")
KEYS = {"sarvam": "SARVAM_API_KEY", "groq": "GROQ_API_KEY", "wispr": "WISPR_API_KEY"}
LABELS = {"sarvam": "Sarvam AI (saaras:v4, code-mixed)", "groq": "Whisper large v3 (Groq)", "wispr": "Wispr Flow"}


def order() -> list[str]:
    want = [p.strip() for p in os.environ.get("LEHJA_STT", "sarvam,groq,wispr").split(",") if p.strip()]
    return [p for p in want if p in KEYS]


def status() -> dict:
    """Which providers are configured. Never reveals a key."""
    return {p: {"label": LABELS[p], "key": KEYS[p], "set": bool(os.environ.get(KEYS[p]))} for p in order()}


def available() -> list[str]:
    return [p for p in order() if os.environ.get(KEYS[p])]


def _wav(y: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _multipart(fields: dict[str, str], file: tuple[str, bytes, str]) -> tuple[bytes, str]:
    b = uuid.uuid4().hex
    out = io.BytesIO()
    for k, v in fields.items():
        out.write(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    name, data, ctype = file
    out.write(f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\nContent-Type: {ctype}\r\n\r\n'.encode())
    out.write(data)
    out.write(f"\r\n--{b}--\r\n".encode())
    return out.getvalue(), f"multipart/form-data; boundary={b}"


def _post(url: str, body: bytes, headers: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=body, method="POST", headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


# lang: "auto" (detect, best for Hinglish), "hi-IN" or "en-IN"
def _sarvam(y, sr, lang, timeout):
    fields = {"model": "saaras:v4", "mode": "codemix", "language_code": lang if lang in ("hi-IN", "en-IN") else "unknown"}
    body, ctype = _multipart(fields, ("turn.wav", _wav(y, sr), "audio/wav"))
    out = _post(SARVAM_URL, body, {"api-subscription-key": os.environ["SARVAM_API_KEY"], "Content-Type": ctype}, timeout)
    return out.get("transcript", ""), out.get("language_code")


def _groq(y, sr, lang, timeout):
    fields = {"model": os.environ.get("GROQ_STT_MODEL", "whisper-large-v3"), "response_format": "json", "temperature": "0"}
    if lang in ("hi-IN", "en-IN"):
        fields["language"] = lang[:2]
    # a prompt in the style we expect nudges Whisper to keep English words in English
    fields["prompt"] = "haan ji, paise aa gaye, theek hai, PIN, OTP, premium."
    body, ctype = _multipart(fields, ("turn.wav", _wav(y, sr), "audio/wav"))
    out = _post(GROQ_URL, body, {"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}", "Content-Type": ctype}, timeout)
    return out.get("text", ""), lang


def _wispr(y, sr, lang, timeout):
    t = wispr.transcribe(y, sr, ["hi", "en"] if lang == "auto" else [lang[:2]], timeout=timeout)
    if t.get("error"):
        raise RuntimeError(t["error"])
    return t.get("text", ""), t.get("language")


CALLS = {"sarvam": _sarvam, "groq": _groq, "wispr": _wispr}


def transcribe(y: np.ndarray, sr: int, lang: str = "auto", timeout: float = 12, only: str = "") -> dict:
    """{"text", "provider", "language", "ms", "tried": [{provider, error}]}. Never raises."""
    tried = []
    for p in ([only] if only in available() else available()):
        t0 = time.perf_counter()
        try:
            text, language = CALLS[p](y, sr, lang, timeout)
            text = (text or "").strip()
            if text:
                return {"text": text, "provider": p, "language": language, "ms": round((time.perf_counter() - t0) * 1000), "tried": tried}
            tried.append({"provider": p, "error": "empty"})
        except urllib.error.HTTPError as e:
            tried.append({"provider": p, "error": f"http {e.code}"})
        except Exception as e:  # noqa: BLE001
            tried.append({"provider": p, "error": type(e).__name__})
    return {"text": "", "provider": None, "language": None, "ms": 0, "tried": tried,
            "reason": "no_provider" if not available() else "all_failed"}
