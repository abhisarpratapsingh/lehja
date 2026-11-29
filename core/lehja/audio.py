"""Audio loading and channel normalisation.

Everything downstream works on mono float32 audio at 16 kHz, normalised to a fixed
speech level (not to its peak), with DC offset removed. Phone audio (8 kHz) is upsampled so features stay
comparable across channels.
"""

from __future__ import annotations

import io
import shutil
import subprocess
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 16000


class AudioTooLong(ValueError):
    """The recording is longer than the caller allows; raised before the audio is analysed."""


def _decode_with_ffmpeg(data: bytes, max_seconds: float | None = None) -> tuple[np.ndarray, int]:
    """Fallback for browser formats (webm/ogg/mp4) when ffmpeg is available."""
    if not shutil.which("ffmpeg"):
        raise ValueError("Unsupported audio format and ffmpeg is not installed")
    # Feed ffmpeg through stdin: no temp file (Windows cannot reopen an open NamedTemporaryFile).
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", str(TARGET_SR),
         *(["-t", f"{max_seconds + 1:.0f}"] if max_seconds else []), "-f", "wav", "pipe:1"],
        input=data, capture_output=True, check=False, timeout=30,
    )
    if proc.returncode != 0:
        raise ValueError(f"Could not decode audio: {proc.stderr.decode()[:200]}")
    y, sr = sf.read(io.BytesIO(proc.stdout), dtype="float32")
    return y, sr


def decode(data: bytes | str, max_seconds: float | None = None) -> tuple[np.ndarray, int]:
    """Decode to mono float32 at the file's own level (no normalising), 16 kHz.
    With max_seconds, a longer recording raises AudioTooLong: read from the file header before
    decoding when the format has one, and ffmpeg stops decoding just past the limit."""
    if max_seconds and isinstance(data, (bytes, bytearray)):
        try:
            info = sf.info(io.BytesIO(data))
            if info.samplerate and info.frames / info.samplerate > max_seconds:
                raise AudioTooLong(f"{info.frames / info.samplerate:.0f} s")
        except AudioTooLong:
            raise
        except Exception:  # noqa: BLE001 (no readable header: checked after decoding)
            pass
    try:
        if isinstance(data, (bytes, bytearray)):
            y, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
        else:
            y, sr = sf.read(data, dtype="float32", always_2d=False)
    except Exception:
        if isinstance(data, str):
            with open(data, "rb") as fh:
                data = fh.read()
        y, sr = _decode_with_ffmpeg(data, max_seconds)
    y = np.asarray(y, dtype=np.float32)
    if max_seconds and sr and len(y) / sr > max_seconds:
        raise AudioTooLong(f"{len(y) / sr:.0f} s")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != TARGET_SR:
        g = gcd(int(sr), TARGET_SR)
        y = resample_poly(y, TARGET_SR // g, int(sr) // g).astype(np.float32)
    return y, TARGET_SR


def level_stats(y: np.ndarray, sr: int = TARGET_SR) -> dict:
    """How the take was recorded, measured before normalising hides it."""
    if not y.size:
        return {"peak": 0.0, "clipped": 0.0, "speech_dbfs": -120.0, "room_dbfs": -120.0, "snr_db": 0.0, "seconds": 0.0}
    peak = float(np.max(np.abs(y)))
    clipped = float(np.mean(np.abs(y) > 0.985))
    hop = sr // 50
    frames = y[: len(y) // hop * hop].reshape(-1, hop) if len(y) >= hop else y.reshape(1, -1)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    srt = np.sort(rms)
    loud = srt[-max(1, len(rms) // 5):]          # the loudest fifth: the speech
    room = srt[: max(1, len(rms) // 10)]         # the quietest tenth: the room between and around words
    speech_db, room_db = 20 * np.log10(np.mean(loud)), 20 * np.log10(np.mean(room))
    return {"peak": round(peak, 4), "clipped": round(clipped, 5), "speech_dbfs": round(float(speech_db), 1),
            "room_dbfs": round(float(room_db), 1), "snr_db": round(float(speech_db - room_db), 1),
            "seconds": round(len(y) / sr, 2)}


def trim_edges(y: np.ndarray, sr: int = TARGET_SR, floor_db: float = -38.0, pad: float = 0.25) -> np.ndarray:
    """Cut silence before the first and after the last sound (38 dB under the peak),
    keeping a short margin. Pauses inside the speech are kept: they are part of the signal."""
    if y.size < sr // 5:
        return y
    hop = sr // 100
    n = len(y) // hop
    if n < 3:
        return y
    rms = np.sqrt(np.mean(y[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms / (np.max(rms) + 1e-12))
    on = np.where(db > floor_db)[0]
    if not on.size:
        return y
    a = max(0, on[0] * hop - int(pad * sr))
    b = min(len(y), (on[-1] + 1) * hop + int(pad * sr))
    return y[a:b]


def load_audio(data: bytes | str) -> tuple[np.ndarray, int]:
    """Load WAV/FLAC/browser audio bytes or a file path. Returns (mono float32, 16000),
    edge silence trimmed, peak-normalised."""
    y, sr = decode(data)
    return normalise(trim_edges(y, sr), sr)


SPEECH_TARGET_DBFS = -15.0  # level of the loudest fifth of 20 ms frames after normalising


def speech_level(y: np.ndarray, sr: int = TARGET_SR) -> float:
    """RMS of the loudest fifth of 20 ms frames: the level of the voice, not of one click."""
    hop = max(1, sr // 50)
    if y.size < hop:
        return float(np.sqrt(np.mean(y ** 2) + 1e-12)) if y.size else 0.0
    frames = y[: y.size // hop * hop].reshape(-1, hop)
    rms = np.sort(np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12))
    return float(np.mean(rms[-max(1, rms.size // 5):]))


def normalise(y: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    """Mono, 16 kHz, DC removed, the voice brought to a fixed level.

    Gain follows the speech, not the peak, so a click, a knock or a plosive cannot set the level
    of the whole take, and a talker across the room (quieter, with a peakier echo) lands at the
    same level as one holding the phone. Peaks the gain pushes past 0.9 are rounded off by a soft
    limiter; pitch and timing do not notice, and loudness is then read against the speaker's own
    normal, never as an absolute."""
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != TARGET_SR:
        g = gcd(int(sr), TARGET_SR)
        y = resample_poly(y, TARGET_SR // g, int(sr) // g).astype(np.float32)
        sr = TARGET_SR
    y = y - float(np.mean(y)) if y.size else y
    lvl = speech_level(y, sr)
    if lvl > 1e-7:
        y = y * (10 ** (SPEECH_TARGET_DBFS / 20) / lvl)
        over = np.abs(y) > 0.9
        if over.any():  # soft knee: 0.9 stays 0.9, anything louder bends toward 1.0
            a = np.abs(y[over])
            y[over] = np.sign(y[over]) * (0.9 + 0.1 * np.tanh((a - 0.9) / 0.1))
    return y.astype(np.float32), sr
