"""Lehja client: add the tone channel to any voice pipeline in three lines.

    from lehja_client import Lehja
    lehja = Lehja("http://localhost:3000")
    turn = lehja.analyze("turn.wav", transcript=text_from_your_stt, speaker_id="kamla")
    messages = lehja.wrap("turn.wav", messages, transcript=text_from_your_stt)["messages"]

Standard library only. Works with any STT (Wispr Flow, Whisper, a phone bot) and any LLM.
"""

from __future__ import annotations

import json
import mimetypes
import uuid
import urllib.request


class Lehja:
    def __init__(self, base_url: str = "http://localhost:3000", timeout: float = 30):
        self.base = base_url.rstrip("/")
        self.timeout = timeout

    def _post(self, path: str, fields: dict, audio: str | bytes, raw: bool = False):
        boundary = uuid.uuid4().hex
        data = audio if isinstance(audio, bytes) else open(audio, "rb").read()
        name = "turn.wav" if isinstance(audio, bytes) else audio.rsplit("/", 1)[-1]
        ctype = mimetypes.guess_type(name)[0] or "audio/wav"
        body = b""
        for k, v in fields.items():
            body += f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
        body += (f'--{boundary}\r\nContent-Disposition: form-data; name="audio"; filename="{name}"\r\n'
                 f"Content-Type: {ctype}\r\n\r\n").encode() + data + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(self.base + path, data=body, method="POST",
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            out = r.read().decode()
        return out if raw else json.loads(out)

    def analyze(self, audio: str | bytes, transcript: str = "", speaker_id: str = "") -> dict:
        """Full result: lml, signals with reasons, the Reflex decision, pitch track."""
        return self._post("/api/analyze", {"transcript": transcript, "speaker_id": speaker_id}, audio)

    def lml(self, audio: str | bytes, transcript: str = "", speaker_id: str = "") -> str:
        return self._post("/api/analyze", {"transcript": transcript, "speaker_id": speaker_id,
                                           "format": "lml"}, audio, raw=True)

    def emotionml(self, audio: str | bytes, transcript: str = "") -> str:
        """W3C EmotionML 1.0, for tools that already read the standard."""
        return self._post("/api/analyze", {"transcript": transcript, "format": "emotionml"}, audio, raw=True)

    def wrap(self, audio: str | bytes, messages: list[dict], transcript: str = "", speaker_id: str = "") -> dict:
        """Your chat history in, the same history out with the new user turn in LML."""
        return self._post("/api/lml/wrap", {"messages": json.dumps(messages), "transcript": transcript,
                                            "speaker_id": speaker_id}, audio)
