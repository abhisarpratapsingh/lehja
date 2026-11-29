"""Print the new measurements on generated voices, to read before tuning a detector.

    python bench/probe.py
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "core"))

from stress import run, utter  # noqa: E402
from tests import synth as S  # noqa: E402

KEYS = ["final_delta", "final_slope", "final_resid", "tail_rise", "decl_slope", "final_db_delta",
        "hnr", "cpps", "spectral_tilt", "creak_end", "npvi", "f0_range", "articulation_rate"]


def show(name, a, dt=None):
    f = a.features
    sig = {k: round(a.get(k), 2) for k in ("question", "flat", "heated", "hesitation")}
    print(f"{name:<22}" + (f"{dt:4.2f}s " if dt is not None else "") + " ".join(f"{k}={f.get(k, 0):+.2f}" for k in KEYS), sig)


if __name__ == "__main__":
    for m in [0.0, -0.8, 1.0, 1.5, 3.0]:
        for f0 in [85, 180]:
            t = time.time()
            a = run(utter(f0, m, 4.5, 3))
            show(f"end {m:+.1f} @{f0}", a, time.time() - t)
    for f0 in [85, 180, 260]:
        show(f"resigned @{f0}", run(S.resigned(f0, 1), "theek hoon"))
        show(f"plain    @{f0}", run(utter(f0, -1.5, 4.5, 3)))
