"""Optional Wispr Flow transcription, used only when WISPR_API_KEY is set.

Lehja runs with no keys. If a Wispr Flow developer key is present and a request arrives
with audio but no transcript, the words come from Wispr Flow's REST API and the tone
comes from Lehja. Request shape per https://api-docs.wisprflow.ai/rest_api_transcribe:
base64 16 kHz WAV, Bearer auth. Not exercised against the live API in this repo's tests
(no key in CI); failures fall back to an empty transcript, never to an error.
"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.request

import numpy as np
import soundfile as sf

URL = os.environ.get("WISPR_API_URL", "https://platform-api.wisprflow.ai/api/v1/dash/api")


def enabled() -> bool:
    return bool(os.environ.get("WISPR_API_KEY"))


def transcribe(y: np.ndarray, sr: int, languages: list[str] | None = None, timeout: float = 15) -> dict:
    """Returns {"text", "source", "error"?}. Never raises."""
    if not enabled():
        return {"text": "", "source": "none"}
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    body = {"audio": base64.b64encode(buf.getvalue()).decode(),
            "language": languages or ["hi", "en"]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), method="POST", headers={
        "Authorization": f"Bearer {os.environ['WISPR_API_KEY']}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = json.loads(r.read().decode())
        return {"text": out.get("text", ""), "source": "wispr_flow",
                "language": out.get("detected_language")}
    except Exception as e:  # noqa: BLE001
        return {"text": "", "source": "wispr_flow", "error": str(e)[:200]}
