"""Synthetic voice-like audio with known ground truth, for testing.

Each "phrase" is a harmonic voice with a chosen pitch contour and a syllable
rhythm. Silences between phrases create pauses. This lets tests assert that
a rising contour reads as a question, that long pauses read as hesitation,
and that two different voices read as two speakers.
"""

from __future__ import annotations

import io

import numpy as np
import soundfile as sf

SR = 16000


def phrase(duration: float, f0_start: float, f0_end: float, *, syl_rate: float = 4.5,
           loud: float = 1.0, tilt: float = 1.0, tail: float | None = None,
           f0_tail_end: float | None = None, seed: int = 0) -> np.ndarray:
    """One voiced phrase. Optional `tail`: final seconds glide to `f0_tail_end`."""
    rng = np.random.default_rng(seed)
    n = int(duration * SR)
    t = np.arange(n) / SR
    f0 = np.linspace(f0_start, f0_end, n)
    if tail and f0_tail_end:
        k = int(tail * SR)
        f0[-k:] = np.linspace(f0[-k], f0_tail_end, k)
    f0 = f0 * (1 + 0.004 * rng.standard_normal(n).cumsum() / np.sqrt(np.arange(1, n + 1)))
    phase = 2 * np.pi * np.cumsum(f0) / SR
    y = np.zeros(n)
    for h in range(1, 25):
        # two formant-ish bumps so it is speech-like rather than a buzz
        amp = (1.0 / h ** tilt) * (1 + 1.5 * np.exp(-((h * 150 - 700) / 300) ** 2)
                                   + 1.0 * np.exp(-((h * 150 - 1800) / 400) ** 2))
        y += amp * np.sin(h * phase)
    # syllable envelope: raised cosine bumps with small dips between syllables
    env = 0.55 + 0.45 * np.cos(np.pi * syl_rate * t) ** 2
    env = np.clip(env, 0, 1) ** 1.5
    ramp = min(int(0.02 * SR), n // 4)
    env[:ramp] *= np.linspace(0, 1, ramp)
    env[-ramp:] *= np.linspace(1, 0, ramp)
    y = y * env
    y = y / (np.max(np.abs(y)) + 1e-9) * 0.5 * loud
    y += 0.002 * rng.standard_normal(n)
    return y.astype(np.float32)


def silence(duration: float, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (0.002 * rng.standard_normal(int(duration * SR))).astype(np.float32)


def join(*parts: np.ndarray) -> np.ndarray:
    return np.concatenate(parts).astype(np.float32)


def to_wav_bytes(y: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, y, SR, format="WAV", subtype="PCM_16")
    return buf.getvalue()


# ---- ready-made utterances -------------------------------------------------

def statement(base: float = 140, seed: int = 0) -> np.ndarray:
    """Falling end: declarative."""
    return join(silence(0.2), phrase(1.6, base * 1.05, base * 0.92, tail=0.35,
                                     f0_tail_end=base * 0.78, seed=seed), silence(0.2))


def question(base: float = 140, seed: int = 0) -> np.ndarray:
    """Same words, rising end: polar question."""
    return join(silence(0.2), phrase(1.6, base * 1.05, base * 0.95, tail=0.35,
                                     f0_tail_end=base * 1.35, seed=seed), silence(0.2))


def fluent(base: float = 140, seed: int = 0) -> np.ndarray:
    return join(silence(0.2), phrase(1.3, base, base * 0.95, seed=seed), silence(0.15),
                phrase(1.3, base * 1.02, base * 0.9, seed=seed + 1), silence(0.2))


def hesitant(base: float = 140, seed: int = 0) -> np.ndarray:
    return join(silence(0.2), phrase(0.5, base, base * 0.97, syl_rate=3.2, seed=seed),
                silence(1.1), phrase(0.4, base, base * 0.98, syl_rate=3.0, seed=seed + 1),
                silence(1.3), phrase(0.6, base * 0.98, base * 0.92, syl_rate=3.2, seed=seed + 2),
                silence(0.2))


def two_speakers(seed: int = 0) -> np.ndarray:
    """Main speaker (older woman, ~200 Hz) with a man (~105 Hz) prompting in between."""
    a = 200.0
    b = 105.0
    return join(
        silence(0.2),
        phrase(1.2, a, a * 0.95, seed=seed),
        silence(0.3),
        phrase(1.0, b, b * 0.97, loud=0.7, tilt=1.4, seed=seed + 5),
        silence(0.3),
        phrase(1.2, a * 1.02, a * 0.93, seed=seed + 1),
        silence(0.3),
        phrase(0.9, b * 1.03, b * 0.96, loud=0.7, tilt=1.4, seed=seed + 6),
        silence(0.2),
    )


def one_speaker_long(base: float = 200.0, seed: int = 0) -> np.ndarray:
    return join(silence(0.2), phrase(1.2, base, base * 0.95, seed=seed), silence(0.3),
                phrase(1.0, base * 1.05, base * 0.97, seed=seed + 1), silence(0.3),
                phrase(1.2, base * 1.02, base * 0.93, seed=seed + 2), silence(0.3),
                phrase(0.9, base * 1.03, base * 0.96, seed=seed + 3), silence(0.2))


def free_speech(base: float = 200.0, seed: int = 0) -> np.ndarray:
    """Natural, uneven rhythm: phrases and pauses of varied length."""
    durs = [0.6, 1.8, 0.9, 1.5, 0.5, 1.2]
    gaps = [0.25, 0.9, 0.4, 0.7, 0.3]
    parts = [silence(0.2)]
    for i, d in enumerate(durs):
        parts.append(phrase(d, base * (1 + 0.04 * ((i % 3) - 1)), base * 0.93, seed=seed + i))
        if i < len(gaps):
            parts.append(silence(gaps[i]))
    parts.append(silence(0.2))
    return join(*parts)


def reading(base: float = 200.0, seed: int = 0) -> np.ndarray:
    """Recited answer: equal-length phrases, equal pauses, flat pitch."""
    parts = [silence(0.2)]
    for i in range(5):
        parts.append(phrase(1.0, base, base * 0.99, seed=seed + i))
        parts.append(silence(0.4))
    return join(*parts)


def resigned(base: float = 140, seed: int = 0) -> np.ndarray:
    """A drained, flat answer: almost no pitch movement, slow, soft and breathy, sinking at the end."""
    return join(silence(0.2), phrase(0.9, base * 0.97, base * 0.95, syl_rate=2.6, tilt=1.7, seed=seed),
                silence(0.7), phrase(1.1, base * 0.95, base * 0.92, syl_rate=2.4, tilt=1.8, tail=0.3,
                                     f0_tail_end=base * 0.89, seed=seed + 1), silence(0.2))
