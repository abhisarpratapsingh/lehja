"""Stress test: how the detectors hold up across the voices and channels real users bring.

Generated voices only (known answers), so this finds weak spots; it does not measure
real-speech accuracy (that is the lab and bench/run_bench.py). Sweeps:
  pitch      85 Hz (deep) .. 300 Hz (child-like)
  rise/fall  how far the end of a question rises (or a statement falls), in semitones
  channel    clean, room noise (SNR 20 dB and 10 dB), phone line (8 kHz band-limited), and
             distance: the talker at 0.6 m (arm's length), 1.0 m and 1.5 m from the microphone,
             with the level falling with distance, a room echo and a fixed room-noise floor
  quality    distant takes with a usable signal must not be sent back for a retake
  pace       slow and fast syllable rates
Prints accuracy per condition, and false alarms (heated, hesitant, second voice) on plain speech.

    python bench/stress.py
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict
from math import gcd

import numpy as np
from scipy.signal import resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "core"))

from lehja import quality  # noqa: E402
from lehja.audio import level_stats, normalise, trim_edges  # noqa: E402
from lehja.baseline import Baseline  # noqa: E402
from lehja.detectors import analyze  # noqa: E402
from lehja.features import extract  # noqa: E402
from tests import synth as s  # noqa: E402

SR = 16000


def utter(f0: float, end_st: float, rate: float, seed: int) -> np.ndarray:
    """One 1.8 s phrase whose last 0.35 s moves end_st semitones (+ rise, - fall)."""
    tail = f0 * 0.95 * 2 ** (end_st / 12)
    return s.join(s.silence(0.25, seed), s.phrase(1.8, f0 * 1.04, f0 * 0.95, syl_rate=rate, tail=0.35,
                                                   f0_tail_end=tail, seed=seed), s.silence(0.25, seed + 1))


def far(y: np.ndarray, d: float, seed: int, noise_dbfs: float = -58.0) -> np.ndarray:
    """The same voice d metres away in an ordinary room. Level falls 6 dB per doubling of distance
    from a 0.3 m reference, the echo grows against the direct sound (critical distance 0.8 m,
    RT60 0.45 s), and the room's own noise floor stays where it is, so the signal-to-room ratio
    drops as the talker steps back. No automatic gain here: this is the hardest case (at 1.5 m
    speech arrives around -42 dBFS, where the old absolute-level check asked for a retake)."""
    rng = np.random.default_rng(seed)
    n = int(0.45 * SR)
    t = np.arange(n) / SR
    tail = rng.standard_normal(n) * np.exp(-6.9 * t / 0.45)
    tail[: int(0.004 * SR)] = 0.0                                   # early gap before reflections
    tail *= np.sqrt((d / 0.8) ** 2 / (np.sum(tail ** 2) + 1e-12))  # reverberant / direct energy
    rir = np.concatenate([[1.0], tail])
    # 0.25: a phone microphone with its own processing off hears close speech near -30 dBFS
    wet = np.convolve(y, rir)[: len(y)] * (0.3 / d) * 0.25
    floor = 10 ** (noise_dbfs / 20) * rng.standard_normal(len(wet))
    return (wet + floor).astype(np.float32)


def channel(y: np.ndarray, kind: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind.startswith("d"):
        return far(y, float(kind[1:]), seed)
    if kind.startswith("noise"):
        snr = float(kind[5:])
        p = float(np.mean(y[np.abs(y) > 0.01] ** 2)) if np.any(np.abs(y) > 0.01) else 1e-4
        y = y + rng.standard_normal(len(y)).astype(np.float32) * np.sqrt(p / 10 ** (snr / 10))
    elif kind == "phone":
        g = gcd(SR, 8000)
        y8 = resample_poly(y, 8000 // g, SR // g)                     # an 8 kHz phone line
        y8 = y8 + 0.003 * rng.standard_normal(len(y8))
        y = resample_poly(y8, SR // g, 8000 // g).astype(np.float32)
    return y.astype(np.float32)


def _feat(y: np.ndarray):
    y, sr = normalise(trim_edges(y, SR), SR)
    return extract(y, sr)


def run(y: np.ndarray, transcript: str = "paise aa gaye"):
    y, sr = normalise(trim_edges(y, SR), SR)
    return analyze(extract(y, sr), Baseline(), transcript)


def main() -> None:
    pitches = [85, 110, 140, 180, 220, 260, 300]
    ends = {"question": [1.0, 1.5, 2.0, 3.0, 4.5, 6.0], "statement": [0.0, -0.8, -1.5, -3.0, -4.5]}
    channels = ["clean", "noise20", "noise10", "phone", "d0.6", "d1.0", "d1.5"]
    rates = [3.2, 5.5]
    acc = defaultdict(lambda: [0, 0])
    false_alarm = defaultdict(lambda: [0, 0])
    misses = []
    retakes = defaultdict(lambda: [0, 0])
    seed = 0
    for ch in channels:
        for f0 in pitches:
            for rate in rates:
                for label, moves in ends.items():
                    for m in moves:
                        seed += 1
                        y = channel(utter(f0, m, rate, seed), ch, seed)
                        a = run(y)
                        if ch.startswith("d"):  # would the quality check send this take back?
                            q = quality.assess(level_stats(y), _feat(y), "turn")
                            retakes[ch][0] += not q["ok"]
                            retakes[ch][1] += 1
                        if not a.signals:
                            acc[("abstained", ch)][1] += 1
                            continue
                        said_q = a.signals["question"].label.endswith("question")
                        ok = said_q == (label == "question")
                        for key in (("channel", ch), ("pitch", f0), ("rate", rate), ("move", m)):
                            acc[key][0] += ok
                            acc[key][1] += 1
                        if not ok:
                            misses.append(f"{ch:8} {f0:>3} Hz rate {rate} {label:9} end {m:+.1f} st -> measured {a.features['final_delta']:+.1f}")
                        if label == "statement":
                            for sig in ("heated", "hesitation", "second_voice", "flat"):
                                false_alarm[(sig, ch)][0] += a.get(sig) >= 0.55
                                false_alarm[(sig, ch)][1] += 1

    def show(title, kind):
        print(f"\n{title}")
        for (k, v), (ok, n) in sorted(acc.items(), key=lambda x: str(x[0])):
            if k == kind:
                print(f"  {str(v):>8}  {ok:>3}/{n:<3} {ok / n:6.0%}")
    total = [sum(v[0] for k, v in acc.items() if k[0] == "channel"), sum(v[1] for k, v in acc.items() if k[0] == "channel")]
    print(f"QUESTION vs STATEMENT, no calibration: {total[0]}/{total[1]} = {total[0] / max(1, total[1]):.0%}")
    show("by channel", "channel")
    show("by pitch (Hz)", "pitch")
    show("by end movement (semitones)", "move")
    show("by pace (syllables/s)", "rate")
    print("\nFALSE ALARMS on plain statements (should be near 0%)")
    for (sig, ch), (n_on, n) in sorted(false_alarm.items()):
        if n_on:
            print(f"  {sig:<13} {ch:<8} {n_on}/{n}")
    # the other side of "flat": a really drained voice must still be heard as flat
    hit = [0, 0]
    for f0 in pitches:
        for ch in ("clean", "phone"):
            seed += 1
            a = run(channel(s.resigned(f0, seed), ch, seed), "theek hoon")
            hit[0] += a.get("flat") >= 0.55
            hit[1] += 1
    print(f"FLAT heard on a drained voice (should be high): {hit[0]}/{hit[1]}")
    for ch, (bad, n) in sorted(retakes.items()):
        print(f"RETAKE asked at {ch[1:]} m (should be 0): {bad}/{n}")
    rf = rise_fall_check()
    print(f"RISE-FALL question, calibrated (should be all): {rf[0]}/{rf[1]}   "
          f"lifted statement peaking early heard as question (should be 0): {rf[2]}/{rf[3]}")
    print(f"\n{len(misses)} misses" + (":" if misses else ""))
    for m in misses[:40]:
        print("  " + m)


def rise_fall_check() -> tuple[int, int, int, int]:
    """With a personal baseline: a line lifted well above the speaker's normal that peaks late and
    falls only on the last syllable is a question; a lifted line that peaks early and drifts
    down (an excited statement) is not."""
    from lehja.features import hz_to_st
    hit = n = fa = m = 0
    for i, f0 in enumerate([95, 120, 150, 190, 240]):
        base = Baseline(level="personal")
        base.stats["f0_median"] = [float(hz_to_st(f0)), 1.6]
        base.stats["question_rise"], base.stats["statement_fall"] = [6.0, 2.1], [-2.0, 0.6]
        for k in range(3):
            sd = 1000 + 10 * i + k
            q = s.join(s.silence(0.25, sd), s.phrase(1.8, f0 * 1.35, f0 * 1.5, syl_rate=4.5, tail=0.28,
                                                     f0_tail_end=f0 * 0.85, seed=sd), s.silence(0.25, sd + 1))
            st = s.join(s.silence(0.25, sd), s.phrase(1.8, f0 * 1.65, f0 * 1.12, syl_rate=4.5, tail=0.28,
                                                      f0_tail_end=f0 * 0.85, seed=sd), s.silence(0.25, sd + 1))
            for y, is_q in ((q, True), (st, False)):
                yy, sr = normalise(trim_edges(y, SR), SR)
                said = analyze(extract(yy, sr), base, "aap kal aa rahe hain").signals["question"].label.endswith("question")
                if is_q:
                    hit += said
                    n += 1
                else:
                    fa += said
                    m += 1
    return hit, n, fa, m


if __name__ == "__main__":
    main()
