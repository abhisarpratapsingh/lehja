"""Lehja Minimal-Pairs Bench.

Each pair is the SAME words said two ways (question vs statement, sincere vs
reluctant yes, alone vs coached, sure vs unsure). Because the words match,
a transcript-only system can at best get one clip of each pair right.
Lehja has to tell them apart from the voice alone.

Real use:
    1. Record clips into bench/clips/ (WAV, any sample rate).
    2. List them in bench/pairs.csv:  task,clip,label,transcript,speaker
       (speaker is optional: the name used on the Calibrate screen)
    3. python bench/run_bench.py        -> bench/results.json (shown in the web app)
       Scores every clip twice: against the population baseline (no enrollment)
       and, where the speaker has a saved calibration, against their own voice.

Sanity check of the pipeline without recordings (NOT a claim about real speech):
    python bench/run_bench.py --synthetic
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "core"))

from lehja import lexicon as lx  # noqa: E402
from lehja.audio import load_audio  # noqa: E402
from lehja.baseline import Baseline, BaselineStore  # noqa: E402
from lehja.detectors import analyze  # noqa: E402
from lehja.features import extract  # noqa: E402

TASKS = {
    # task: (positive label, negative label, lehja predicate, text-only predicate)
    "question": ("question", "statement",
                 lambda a: a.signals["question"].label.endswith("question"),
                 lambda t: t.strip().endswith("?") or lx.tokens(t)[:1] in (["kya"], ["क्या"])),
    "agreement": ("reluctant", "sincere",
                  lambda a: a.signals.get("agreement") is not None
                  and a.signals["agreement"].label in ("reluctant", "confused"),
                  lambda t: bool(lx.phrases_in(t, lx.HEDGES))),
    "second_voice": ("coached", "alone",
                     lambda a: a.get("second_voice") >= 0.5,
                     lambda t: False),
    "hesitation": ("unsure", "sure",
                   lambda a: a.get("hesitation") >= 0.5,
                   lambda t: bool(lx.count_in(lx.tokens(t), lx.FILLERS) or lx.phrases_in(t, lx.HEDGES))),
}


def evaluate(rows: list[dict], loader, base_for=lambda r: Baseline()) -> dict:
    per_task: dict[str, dict] = {}
    details = []
    for r in rows:
        task = r["task"]
        pos, neg, lehja_pred, text_pred = TASKS[task]
        y, sr = loader(r)
        a = analyze(extract(y, sr), base_for(r), r["transcript"])
        truth = r["label"] == pos
        lp = bool(lehja_pred(a)) if a.signals else False
        tp = bool(text_pred(r["transcript"]))
        t = per_task.setdefault(task, {"task": task, "n": 0, "lehja_ok": 0, "text_ok": 0})
        t["n"] += 1
        t["lehja_ok"] += int(lp == truth)
        t["text_ok"] += int(tp == truth)
        details.append({"task": task, "clip": r.get("clip", ""), "label": r["label"],
                        "lehja": pos if lp else neg, "text_only": pos if tp else neg})
    tasks = [{"task": t["task"], "pairs": t["n"] // 2, "clips": t["n"],
              "text_only": t["text_ok"] / t["n"], "lehja": t["lehja_ok"] / t["n"]}
             for t in per_task.values()]
    return {"available": True, "tasks": tasks, "details": details}


def synthetic_rows():
    sys.path.insert(0, os.path.join(HERE, "..", "core"))
    from tests import synth as s
    rows = []
    for i in range(10):
        b = 110 + 15 * i
        rows += [
            {"task": "question", "label": "question", "transcript": "paise aa gaye", "_y": s.question(b, i)},
            {"task": "question", "label": "statement", "transcript": "paise aa gaye", "_y": s.statement(b, i)},
            {"task": "hesitation", "label": "unsure", "transcript": "haan maine liya hai", "_y": s.hesitant(b, i)},
            {"task": "hesitation", "label": "sure", "transcript": "haan maine liya hai", "_y": s.fluent(b, i)},
            {"task": "second_voice", "label": "coached", "transcript": "haan theek hai", "_y": s.two_speakers(i)},
            {"task": "second_voice", "label": "alone", "transcript": "haan theek hai",
             "_y": s.one_speaker_long(200, i)},
        ]
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="pipeline sanity check on generated audio")
    ap.add_argument("--dir", default=HERE, help="folder holding pairs.csv, clips/ and baselines/")
    ap.add_argument("--out", default=None, help="default: <dir>/results.json")
    pre, _ = ap.parse_known_args()
    root = os.path.abspath(pre.dir)
    lab_bases = os.path.join(root, "baselines")  # voice profiles imported from the in-app lab
    ap.add_argument("--baselines", default=lab_bases if os.path.isdir(lab_bases) else os.path.join(
        os.environ.get("LEHJA_DATA_DIR", os.path.join(HERE, "..", "core", "data")), "baselines"),
        help="folder of saved calibrations (copy out of Docker with: docker compose cp lehja:/app/data ./core/)")
    args = ap.parse_args()
    args.out = args.out or os.path.join(root, "results.json")

    if args.synthetic:
        rows = synthetic_rows()
        res = evaluate(rows, lambda r: (r["_y"], 16000))
        res["source"] = "synthetic"
        res["note"] = ("SYNTHETIC sanity check on generated voices. Proves the pipeline works; "
                       "it is not a claim about real speech. Replace with recorded pairs.")
    else:
        path = os.path.join(root, "pairs.csv")
        with open(path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        load = lambda r: load_audio(os.path.join(root, "clips", r["clip"]))  # noqa: E731
        res = evaluate(rows, load)
        speakers = sorted({r.get("speaker") or "" for r in rows} - {""})
        res["source"] = "recorded"
        res["note"] = (f"{len(rows)} recorded clips from {len(speakers) or 'unnamed'} speaker(s), "
                       "same words said two ways, no enrollment (population baseline).")
        store = BaselineStore(args.baselines)
        known = {sp: store.load(sp) for sp in speakers}
        cal_rows = [r for r in rows if known.get(r.get("speaker") or "")]
        if cal_rows:
            cal = evaluate(cal_rows, load, lambda r: known[r["speaker"]])
            res["calibrated"] = {"tasks": cal["tasks"], "details": cal["details"],
                                 "note": f"{len(cal_rows)} clips scored against each speaker's own calibration."}
            missing = [sp for sp, b in known.items() if not b]
            if missing:
                print("no saved calibration for:", ", ".join(missing))

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    for t in res["tasks"]:
        print(f"{t['task']:<13} clips={t['clips']:<3} text-only={t['text_only']:.0%}  lehja={t['lehja']:.0%}")
    for t in res.get("calibrated", {}).get("tasks", []):
        print(f"{t['task']:<13} clips={t['clips']:<3} lehja, calibrated={t['lehja']:.0%}")
    print("->", args.out)


if __name__ == "__main__":
    main()
