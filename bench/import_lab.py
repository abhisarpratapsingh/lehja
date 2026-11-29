"""Merge recordings from the in-app lab ("Test it") into the bench.

Each tester downloads one zip from the lab: clips/*.wav, pairs.csv, baselines/<name>.json.
Collect everyone's zips, then:

    python bench/import_lab.py ~/Downloads/lehja-lab-*.zip
    python bench/run_bench.py

To keep one session apart from the shared bench (and out of git), give it its own folder
under bench/clips/:  python bench/import_lab.py --dir bench/clips/<session> <zip>
                     python bench/run_bench.py --dir bench/clips/<session>

Clips go to bench/clips/, rows are appended to bench/pairs.csv (duplicates skipped),
voice profiles go to bench/baselines/ so every clip is also scored against its own
speaker's calibration. Recordings are people's voices: commit them only with consent
(bench/clips/ is git-ignored by default).
"""

from __future__ import annotations

import csv
import io
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ["task", "clip", "label", "transcript", "speaker"]


def main(paths: list[str], root: str = HERE) -> None:
    if not paths:
        print(__doc__)
        sys.exit(1)
    clips_dir, base_dir = os.path.join(root, "clips"), os.path.join(root, "baselines")
    os.makedirs(clips_dir, exist_ok=True)
    os.makedirs(base_dir, exist_ok=True)
    pairs = os.path.join(root, "pairs.csv")
    have = set()
    if os.path.exists(pairs):
        with open(pairs, newline="", encoding="utf-8") as fh:
            have = {r["clip"] for r in csv.DictReader(fh)}
    added = 0
    with open(pairs, "a", newline="", encoding="utf-8") as out:
        w = csv.DictWriter(out, fieldnames=FIELDS)
        if not have and out.tell() == 0:
            w.writeheader()
        for path in paths:
            with zipfile.ZipFile(path) as z:
                for name in z.namelist():
                    base = os.path.basename(name)
                    if not base or ".." in name:
                        continue
                    if name.startswith("clips/"):
                        with open(os.path.join(clips_dir, base), "wb") as fh:
                            fh.write(z.read(name))
                    elif name.startswith("baselines/"):
                        with open(os.path.join(base_dir, base), "wb") as fh:
                            fh.write(z.read(name))
                rows = csv.DictReader(io.StringIO(z.read("pairs.csv").decode("utf-8")))
                for r in rows:
                    if r["clip"] in have:
                        continue
                    w.writerow({k: r.get(k, "") for k in FIELDS})
                    have.add(r["clip"])
                    added += 1
            print(f"{os.path.basename(path)}: imported")
    print(f"{added} new clips. Now run: python bench/run_bench.py")


if __name__ == "__main__":
    args = sys.argv[1:]
    root = HERE
    if args[:1] == ["--dir"] and len(args) > 1:  # keep one session apart: --dir bench/clips/<session>
        root, args = os.path.abspath(args[1]), args[2:]
    main(args, root)
