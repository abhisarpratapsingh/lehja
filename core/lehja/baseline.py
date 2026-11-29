"""Calibration: what "normal" sounds like for this speaker.

Three levels, used in order of trust:
  personal   - from the 4-prompt enrollment (saved, reused on every call)
  session    - learned during the current conversation from calm turns
  population - wide default priors so Lehja works from the first second

Every signal is a deviation (z-score) from the best available baseline,
so a naturally slow, quiet or high-pitched speaker is never mislabelled.
"""

from __future__ import annotations

import json
import os
import unicodedata
from dataclasses import asdict, dataclass, field

import numpy as np

from .features import Features, window_features

# Population priors: (mean, sd). Pitch in semitones re 100 Hz.
# Wide on purpose: they only need to be roughly right until a better baseline exists.
POPULATION = {
    "f0_median": (8.0, 5.0),
    "f0_range": (4.0, 2.0),
    "intensity_mean": (74.0, 4.0),  # audio is peak-normalised, so speech sits near -20 dBFS
    "articulation_rate": (4.8, 1.2),
    "pause_ratio": (0.18, 0.10),
    "mean_pause": (0.45, 0.20),
    "jitter": (0.012, 0.006),
    "shimmer": (0.08, 0.04),
    "question_rise": (3.5, 1.5),  # typical final rise on a yes/no question
    "statement_fall": (-2.0, 1.2),  # typical final fall on a statement
    "emphasis_db": (8.0, 3.0),  # how far a stressed word rises above the median
    "emphasis_st": (3.0, 1.5),
    "segment_cv": (0.45, 0.15),  # how uneven their natural speech runs are
    "pause_cv": (0.55, 0.20),  # how uneven their natural pauses are
}

FEATURE_KEYS = ["f0_median", "f0_range", "intensity_mean", "articulation_rate",
                "pause_ratio", "mean_pause", "jitter", "shimmer"]

# Floors so a very steady enrollment does not make every later wobble look extreme.
SD_FLOOR = {
    "f0_median": 1.0, "f0_range": 0.8, "intensity_mean": 2.0, "articulation_rate": 0.5,
    "pause_ratio": 0.05, "mean_pause": 0.12, "jitter": 0.003, "shimmer": 0.02,
    "question_rise": 0.8, "statement_fall": 0.6, "emphasis_db": 1.5, "emphasis_st": 0.8,
    "segment_cv": 0.08, "pause_cv": 0.10,
}


@dataclass
class Baseline:
    level: str = "population"  # population | session | personal
    speaker_id: str | None = None
    stats: dict = field(default_factory=lambda: {k: list(v) for k, v in POPULATION.items()})
    seconds: float = 0.0  # how much speech this baseline is built on
    voiceprint: list[float] | None = None  # [median st, p10, p90] for "is this the same person?"

    def mean(self, key: str) -> float:
        return float(self.stats.get(key, POPULATION[key])[0])

    def sd(self, key: str) -> float:
        return max(float(self.stats.get(key, POPULATION[key])[1]), SD_FLOOR.get(key, 1e-3))

    def z(self, key: str, value: float) -> float:
        return float((value - self.mean(key)) / self.sd(key))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Baseline":
        return cls(**d)


def emphasis_peak(f: Features) -> tuple[float, float]:
    """How far the loudest/highest moment rises above the utterance median."""
    in_speech = np.zeros_like(f.intensity, dtype=bool)
    for s in f.segments:
        in_speech |= (f.int_times >= s.start) & (f.int_times <= s.end)
    if not in_speech.any():
        return 0.0, 0.0
    db = f.intensity[in_speech]
    db_peak = float(np.percentile(db, 98) - np.median(db))
    st = f.st[~np.isnan(f.st)]
    st_peak = float(np.percentile(st, 98) - np.median(st)) if st.size else 0.0
    return db_peak, st_peak


def calibrate(prompts: dict[str, Features], speaker_id: str | None = None) -> Baseline:
    """Build a personal baseline from the 4 enrollment prompts.

    neutral  - a calm sentence read aloud: resting pitch, pace, loudness, statement fall
    question - a spoken yes/no question: this person's own question rise
    emphasis - a sentence with one stressed phrase: their emphasis range
    free     - ~15 s of free speech: their natural pause habit
    """
    stats = {k: list(v) for k, v in POPULATION.items()}
    calm = [f for k, f in prompts.items() if k in ("neutral", "free") and f.speech_time > 0.5]
    if not calm:
        calm = [f for f in prompts.values() if f.speech_time > 0.5]

    # Window-level variability gives realistic personal spreads for pitch/loudness.
    wins = [w for f in calm for w in window_features(f)]
    for key in FEATURE_KEYS:
        vals = [getattr(f, key) for f in calm]
        if not vals:
            continue
        mean = float(np.mean(vals))
        if key == "f0_median" and wins:
            sd = float(np.std([w["st"] for w in wins]))
        elif key == "intensity_mean" and wins:
            sd = float(np.std([w["db"] for w in wins]))
        else:
            # few samples: shrink the population spread toward this person (60%)
            sd = 0.6 * POPULATION[key][1] if len(vals) < 3 else float(np.std(vals))
        stats[key] = [mean, sd]

    if "free" in prompts and prompts["free"].speech_time > 2:
        f = prompts["free"]
        stats["pause_ratio"] = [f.pause_ratio, max(0.6 * POPULATION["pause_ratio"][1], 0.05)]
        if f.n_pauses:
            stats["mean_pause"] = [f.mean_pause, max(0.6 * POPULATION["mean_pause"][1], 0.12)]
        # Their spontaneous rhythm: reading aloud is detected as speech MORE regular than this.
        if len(f.segments) >= 3:
            stats["segment_cv"] = [f.segment_cv, SD_FLOOR["segment_cv"]]
        if f.n_pauses >= 2:
            stats["pause_cv"] = [f.pause_cv, SD_FLOOR["pause_cv"]]

    if "question" in prompts and prompts["question"].voiced_frames > 20:
        rise = prompts["question"].final_delta
        if rise > 0.5:  # only trust it if they actually rose
            stats["question_rise"] = [rise, max(0.35 * rise, SD_FLOOR["question_rise"])]
    if "neutral" in prompts and prompts["neutral"].voiced_frames > 20:
        fall = prompts["neutral"].final_delta
        stats["statement_fall"] = [fall, SD_FLOOR["statement_fall"]]
    if "emphasis" in prompts and prompts["emphasis"].speech_time > 0.5:
        db_peak, st_peak = emphasis_peak(prompts["emphasis"])
        stats["emphasis_db"] = [db_peak, max(0.3 * db_peak, SD_FLOOR["emphasis_db"])]
        stats["emphasis_st"] = [st_peak, max(0.3 * st_peak, SD_FLOOR["emphasis_st"])]

    all_st = np.concatenate([f.st[~np.isnan(f.st)] for f in prompts.values()]) if prompts else np.zeros(0)
    voiceprint = ([float(np.median(all_st)), float(np.percentile(all_st, 10)),
                   float(np.percentile(all_st, 90))] if all_st.size else None)
    return Baseline(level="personal", speaker_id=speaker_id, stats=stats,
                    seconds=float(sum(f.speech_time for f in prompts.values())),
                    voiceprint=voiceprint)


class SessionBaseline:
    """Learns a caller's normal during the conversation, from calm turns only."""

    MIN_SECONDS = 4.0
    ALPHA = 0.35  # weight of each new calm turn

    def __init__(self) -> None:
        self.base = Baseline(level="population")

    def current(self) -> Baseline:
        if self.base.seconds >= self.MIN_SECONDS:
            return Baseline(level="session", stats=self.base.stats, seconds=self.base.seconds)
        return Baseline(level="population")

    def update(self, f: Features, calm: bool) -> None:
        if not calm or f.speech_time < 0.6:
            return
        first = self.base.seconds == 0
        for key in FEATURE_KEYS:
            v = float(getattr(f, key))
            m, sd = self.base.stats[key]
            if first:
                self.base.stats[key] = [v, max(0.6 * POPULATION[key][1], SD_FLOOR[key])]
            else:
                new_m = (1 - self.ALPHA) * m + self.ALPHA * v
                new_sd = float(np.sqrt((1 - self.ALPHA) * sd ** 2 + self.ALPHA * (v - new_m) ** 2))
                self.base.stats[key] = [new_m, max(new_sd, SD_FLOOR[key])]
        self.base.seconds += f.speech_time


class BaselineStore:
    """Personal baselines on disk (JSON), keyed by speaker id."""

    def __init__(self, root: str) -> None:
        self.root = root
        os.makedirs(root, exist_ok=True)

    @staticmethod
    def safe_id(speaker_id: str) -> str:
        """Letters (any script, with their vowel signs), digits, '-' and '_'. 'आशीष' stays 'आशीष'."""
        keep = "".join(c for c in (speaker_id or "").strip().lower()
                       if unicodedata.category(c)[0] in "LMN" or c in "-_")
        return keep[:64] or "default"

    def _path(self, speaker_id: str) -> str:
        return os.path.join(self.root, f"{self.safe_id(speaker_id)}.json")

    def save(self, b: Baseline) -> None:
        with open(self._path(b.speaker_id or "default"), "w", encoding="utf-8") as fh:
            json.dump(b.to_dict(), fh, indent=2)

    def load(self, speaker_id: str) -> Baseline | None:
        p = self._path(speaker_id)
        if not os.path.exists(p):
            return None
        try:
            with open(p, encoding="utf-8") as fh:
                return Baseline.from_dict(json.load(fh))
        except (OSError, ValueError, TypeError):
            return None  # a damaged file must not break every call for this speaker

    def list(self) -> list[str]:
        return sorted(f[:-5] for f in os.listdir(self.root) if f.endswith(".json"))
