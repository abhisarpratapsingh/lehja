"""Who is speaking: an optional speaker-embedding check for the second_voice detector.

Uses WeSpeaker ResNet34 (VoxCeleb, 26.5 MB ONNX, run with ONNX Runtime; weights under CC BY 4.0,
"WeSpeaker, wenet-e2e", https://github.com/wenet-e2e/wespeaker). Features are Kaldi-style 80-band
log-mel filterbanks computed here in NumPy, so there is no torch anywhere.

Optional by design: if `onnxruntime` is not installed or the model file is absent (Vercel), every
function returns None and the detector keeps its pitch-only path. Model path: `LEHJA_SPEAKER_MODEL`,
else `core/data/models/voxceleb_resnet34.onnx`. Set `LEHJA_SPEAKER_MODEL=off` to disable.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

SR = 16000
DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "data" / "models" / "voxceleb_resnet34.onnx"


@lru_cache(maxsize=1)
def _session():
    path = os.environ.get("LEHJA_SPEAKER_MODEL", "")
    if path.lower() in ("off", "0", "none", "false"):
        return None
    p = Path(path) if path else DEFAULT_MODEL
    if not p.is_file():
        return None
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.log_severity_level = 3
    return ort.InferenceSession(str(p), sess_options=opts, providers=["CPUExecutionProvider"])


def available() -> bool:
    return _session() is not None


@lru_cache(maxsize=1)
def _mel_bank(n_fft: int = 512, n_mels: int = 80, lo: float = 20.0, hi: float = SR / 2) -> np.ndarray:
    mel = lambda f: 1127.0 * np.log(1.0 + f / 700.0)
    edges = np.linspace(mel(lo), mel(hi), n_mels + 2)
    fft_mel = mel(np.arange(n_fft // 2) * SR / n_fft)
    bank = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(n_mels):
        l, c, r = edges[m], edges[m + 1], edges[m + 2]
        up = (fft_mel - l) / (c - l)
        down = (r - fft_mel) / (r - c)
        bank[m, : n_fft // 2] = np.maximum(0.0, np.minimum(up, down))
    return bank


def fbank(y: np.ndarray) -> np.ndarray:
    """Kaldi-compatible 80-band log fbank (25 ms Povey window, 10 ms hop, no dither), mean-normalised."""
    x = np.asarray(y, dtype=np.float64) * 32768.0
    flen, hop, n_fft = 400, 160, 512
    if len(x) < flen:
        x = np.pad(x, (0, flen - len(x)))
    n = 1 + (len(x) - flen) // hop
    idx = np.arange(flen)[None, :] + hop * np.arange(n)[:, None]
    fr = x[idx]
    fr = fr - fr.mean(axis=1, keepdims=True)
    fr = np.concatenate([fr[:, :1] - 0.97 * fr[:, :1], fr[:, 1:] - 0.97 * fr[:, :-1]], axis=1)
    win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(flen) / (flen - 1))) ** 0.85
    spec = np.abs(np.fft.rfft(fr * win, n=n_fft)) ** 2
    feats = np.log(np.maximum(spec @ _mel_bank().T, np.finfo(np.float32).eps))
    return (feats - feats.mean(axis=0, keepdims=True)).astype(np.float32)


def embed(y: np.ndarray) -> np.ndarray | None:
    """Unit-length 256-d voice embedding of a 16 kHz mono chunk, or None without the model."""
    s = _session()
    if s is None or len(y) < SR * 0.4:
        return None
    e = s.run(None, {"feats": fbank(y)[None]})[0][0]
    return e / (np.linalg.norm(e) + 1e-9)


def chunks(y: np.ndarray, sr: int, segments, win: float = 1.5, min_len: float = 0.6) -> list[tuple[float, float]]:
    """Speech spans cut into pieces of at most `win` s (the last piece of a run joins its neighbour)."""
    out = []
    for seg in segments:
        t, end = seg.start, seg.end
        while end - t >= min_len:
            b = end if end - t < win + min_len else t + win
            out.append((t, b))
            t = b
    return out


def split(y: np.ndarray, sr: int, segments) -> dict | None:
    """Two-way split of the speech by voice. Returns the cosine between the two groups' mean voices
    (low = two different people), the minority group's spans and its share of speech; None if the
    model is missing or there is too little speech to compare."""
    if sr != SR:
        return None
    spans = chunks(y, sr, segments)
    if len(spans) < 2 or _session() is None:  # a short turn never loads the model
        return None
    E = [embed(y[int(a * sr): int(b * sr)]) for a, b in spans]
    keep = [i for i, e in enumerate(E) if e is not None]
    if len(keep) < 2:
        return None
    spans = [spans[i] for i in keep]
    E = np.stack([E[i] for i in keep])
    dur = np.array([b - a for a, b in spans])
    S = E @ E.T
    i, j = np.unravel_index(np.argmin(S), S.shape)
    lab = (S[:, j] > S[:, i]).astype(int)  # 0 = closer to chunk i, 1 = closer to chunk j
    for _ in range(5):  # a few rounds of 2-means on the sphere
        if lab.min() == lab.max():
            break
        c = [E[lab == k].mean(axis=0) for k in (0, 1)]
        new = (E @ c[1] > E @ c[0]).astype(int)
        if (new == lab).all():
            break
        lab = new
    if lab.min() == lab.max():
        return {"cos": 1.0, "share": 0.0, "spans": [], "n": len(spans)}
    c = [E[lab == k].mean(axis=0) for k in (0, 1)]
    cos = float(c[0] @ c[1] / (np.linalg.norm(c[0]) * np.linalg.norm(c[1]) + 1e-9))
    share = [dur[lab == k].sum() / dur.sum() for k in (0, 1)]
    minor = int(np.argmin(share))
    return {"cos": cos, "share": float(share[minor]), "n": len(spans),
            "spans": [spans[k] for k in range(len(spans)) if lab[k] == minor]}
