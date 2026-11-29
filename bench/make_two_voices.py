# Generates the bench/second_voice.py set. Needs kokoro-onnx (its own venv) and the Kokoro v1.0
# model files; set KOKORO_DIR to their folder. Usage: python bench/make_two_voices.py <out_dir>
"""Build a two-speaker / one-speaker set with Kokoro TTS for the second_voice bench.
Run with the tts-kokoro venv. Writes 16 kHz WAVs + manifest.csv into argv[1]."""
import csv, itertools, sys
from pathlib import Path
import numpy as np, soundfile as sf
from kokoro_onnx import Kokoro

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
import os
M = Path(os.environ.get("KOKORO_DIR", "tts-models"))  # holds kokoro-v1.0.onnx and voices-v1.0.bin
k = Kokoro(str(M / "kokoro-v1.0.onnx"), str(M / "voices-v1.0.bin"))
F = ["af_bella", "af_sarah", "bf_emma", "hf_alpha", "hf_beta", "af_nicole"]
Mv = ["am_adam", "am_michael", "bm_george", "hm_omega", "hm_psi", "bm_lewis"]
MAIN = ["I wanted to ask about my policy renewal for next month.",
        "The payment went through yesterday, but the receipt never arrived.",
        "My address changed last year, so the records might be old."]
AFTER = ["Please send it to the new email address on file.",
         "Can you check that for me before the end of the day?",
         "I think that is everything I needed to sort out."]
ASIDE = ["Tell them the number is on the card.", "Ask if they need the date of birth.",
         "Say we already paid for it."]

def tts(text, v, speed=1.0):
    a, sr = k.create(text, voice=v, speed=speed, lang="en-us")
    n = int(len(a) * 16000 / sr)
    return np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.float32)

gap = lambda s: np.zeros(int(16000 * s), np.float32)
rows = []
def two(a, b, i):
    y = np.concatenate([tts(MAIN[i % 3], a), gap(0.35), 0.6 * tts(ASIDE[i % 3], b), gap(0.35), tts(AFTER[i % 3], a)])
    name = f"two_{a}_{b}.wav"; sf.write(OUT / name, y, 16000); rows.append((name, 1, a, b))
pairs = list(itertools.combinations(F, 2)) + list(itertools.combinations(Mv, 2)) + list(zip(F, Mv)) + list(zip(Mv[::-1], F[:4]))
for i, (a, b) in enumerate(pairs):
    two(a, b, i)
for v in F + Mv:
    for i in range(3):
        y = np.concatenate([tts(MAIN[i], v), gap(0.35), tts(ASIDE[(i + 1) % 3], v, 1.05), gap(0.35), tts(AFTER[i], v)])
        name = f"one_{v}_{i}.wav"; sf.write(OUT / name, y, 16000); rows.append((name, 0, v, v))
with open(OUT / "manifest.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["file", "two", "a", "b"]); w.writerows(rows)
print(len(rows), "clips")
