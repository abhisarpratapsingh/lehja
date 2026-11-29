"""Second-voice bench: two-speaker vs one-speaker clips, pitch-only vs pitch + voice embedding.

    python bench/second_voice.py --dir <folder with manifest.csv (file,two,a,b) and 16 kHz WAVs>

The set used for the eighth pass was generated with Kokoro TTS (12 voices, 40 two-speaker clips
where a second voice says one aside at -4.4 dB between the main speaker's sentences, and
36 one-speaker clips of the same shape). It is generated speech, not recorded voices.
Each clip is scored twice: with LEHJA_SPEAKER_MODEL=off (the pitch-only detector, as deployed on
Vercel) and with the embedding model, if it is installed.
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))

from lehja import audio, voices  # noqa: E402
from lehja.baseline import Baseline  # noqa: E402
from lehja.detectors import analyze  # noqa: E402
from lehja.features import extract  # noqa: E402


def run(rows, folder, use_model: bool):
    voices._session.cache_clear()
    os.environ["LEHJA_SPEAKER_MODEL"] = "" if use_model else "off"
    if use_model and not voices.available():
        return None
    out, secs = [], []
    for r in rows:
        y, sr = audio.load_audio((folder / r["file"]).read_bytes())
        t = time.perf_counter()
        s = analyze(extract(y, sr), Baseline()).signals["second_voice"]
        secs.append((time.perf_counter() - t) / (len(y) / sr) * 2.0)
        out.append((r, s.p))
    return out, secs


def report(name, res):
    if res is None:
        print(f"{name}: model not installed")
        return
    out, secs = res
    two = [p for r, p in out if r["two"] == "1"]
    one = [p for r, p in out if r["two"] == "0"]
    same_sex = [p for r, p in out if r["two"] == "1" and r["a"][1] == r["b"][1]]
    hit = sum(p >= 0.5 for p in two)
    hit_ss = sum(p >= 0.5 for p in same_sex)
    fa = sum(p >= 0.5 for p in one)
    print(f"{name}: second voice heard {hit}/{len(two)} (same-sex pairs {hit_ss}/{len(same_sex)}), "
          f"false alarms {fa}/{len(one)}, {sum(secs) / len(secs):.2f} s per 2 s of audio")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    folder = Path(ap.parse_args().dir)
    rows = list(csv.DictReader(open(folder / "manifest.csv")))
    rows = [r for r in rows if (folder / r["file"]).exists()]
    report("pitch only      ", run(rows, folder, False))
    report("pitch + voiceprint", run(rows, folder, True))


if __name__ == "__main__":
    main()
