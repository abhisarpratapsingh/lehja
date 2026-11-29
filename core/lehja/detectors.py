"""Tiers 1 and 2: from measurements to meaning.

Every detector returns a probability, a plain-language reason and, where it
applies, the time span in the audio that triggered it (the evidence clip).
Rules are deliberately explainable: each number can be traced back to a
measurement and to the speaker's own baseline.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import exp

import numpy as np

from . import lexicon as lx
from . import voices
from .baseline import Baseline
from .features import Features, window_features


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + exp(-max(-30.0, min(30.0, x))))


@dataclass
class Signal:
    name: str
    p: float
    label: str
    why: list[str] = field(default_factory=list)
    spans: list[tuple[float, float]] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["p"] = round(self.p, 3)
        d["spans"] = [(round(a, 2), round(b, 2)) for a, b in self.spans]
        return d


@dataclass
class Word:
    text: str
    start: float
    end: float
    emphasis: float = 0.0
    emphasized: bool = False


@dataclass
class Analysis:
    quality: str  # ok | noisy | too_short
    baseline_level: str
    transcript: str
    signals: dict[str, Signal]
    words: list[Word]
    arousal: float
    z: dict[str, float]
    features: dict

    def get(self, name: str) -> float:
        s = self.signals.get(name)
        return s.p if s else 0.0

    def to_dict(self) -> dict:
        return {
            "quality": self.quality,
            "baseline_level": self.baseline_level,
            "transcript": self.transcript,
            "arousal": round(self.arousal, 3),
            "z": {k: round(v, 3) for k, v in self.z.items()},
            "signals": {k: s.to_dict() for k, s in self.signals.items()},
            "words": [asdict(w) | {"emphasis": round(w.emphasis, 3)} for w in self.words],
            "features": self.features,
        }


# --------------------------------------------------------------------------- helpers

def _shrink(p: float, k: float) -> float:
    """Pull a probability toward 0.5 when evidence is weaker (noise, no personal baseline)."""
    return 0.5 + (p - 0.5) * k


def _align_words(f: Features, transcript: str, words: list[dict] | None) -> list[Word]:
    if words:
        return [Word(w["word"], float(w["start"]), float(w["end"])) for w in words if w.get("word")]
    toks = lx._TOKEN.findall(transcript or "")
    if not toks or not f.segments:
        return []
    # No word timings: spread words over speech time in proportion to their length.
    total = sum(len(t) for t in toks)
    speech = [(s.start, s.end) for s in f.segments]
    budget = sum(b - a for a, b in speech)
    out: list[Word] = []
    pos = 0.0
    for t in toks:
        share = budget * len(t) / total
        start = _speech_time_to_clock(speech, pos)
        end = _speech_time_to_clock(speech, pos + share)
        out.append(Word(t, start, end))
        pos += share
    return out


def _speech_time_to_clock(speech: list[tuple[float, float]], t: float) -> float:
    acc = 0.0
    for a, b in speech:
        if acc + (b - a) >= t:
            return a + (t - acc)
        acc += b - a
    return speech[-1][1]


def _emphasis(f: Features, base: Baseline, words: list[Word], final_rise: bool = False) -> None:
    """Stressed words: louder and/or higher than the rest. A question's end rise is not stress."""
    if not words:
        return
    rise_from = f.segments[-1].end - 0.45 if (final_rise and f.segments) else None
    sp = np.zeros_like(f.intensity, dtype=bool)
    for s in f.segments:
        sp |= (f.int_times >= s.start) & (f.int_times <= s.end)
    if not sp.any():
        return
    db_med = float(np.median(f.intensity[sp]))
    vst = f.st[~np.isnan(f.st)]
    st_med = float(np.median(vst)) if vst.size else 0.0
    for w in words:
        isel = (f.int_times >= w.start) & (f.int_times <= w.end)
        psel = (f.times >= w.start) & (f.times <= w.end) & ~np.isnan(f.st)
        db_peak = float(f.intensity[isel].max() - db_med) if isel.any() else 0.0
        st_peak = float(np.nanmax(f.st[psel]) - st_med) if psel.any() else 0.0
        if rise_from is not None and w.end > rise_from:
            st_peak = 0.0  # intonation, not emphasis
        w.emphasis = (max(db_peak, 0) / max(base.mean("emphasis_db"), 1.0)
                      + max(st_peak, 0) / max(base.mean("emphasis_st"), 0.5)) / 2
    ranked = sorted(words, key=lambda w: w.emphasis, reverse=True)
    for w in ranked[:2]:
        if w.emphasis >= 0.75 and len(w.text) > 1:
            w.emphasized = True


def _second_voice(f: Features, base: Baseline) -> Signal:
    wins = window_features(f, win=0.5)
    if len(wins) < 4:
        return Signal("second_voice", 0.05, "single_speaker", ["not enough speech to compare voices"])
    st = np.array([w["st"] for w in wins])
    db = np.array([w["db"] for w in wins])
    order = np.argsort(st)
    best_gap, best_k = 0.0, 0
    # 1-D two-cluster split on pitch (Otsu-style): maximise between-cluster distance
    for k in range(1, len(st)):
        lo, hi = st[order[:k]], st[order[k:]]
        gap = float(np.median(hi) - np.median(lo))
        spread = float(np.std(lo) + np.std(hi)) + 0.5
        score = gap / spread
        if score > best_gap:
            best_gap, best_k = score, k
    lo_idx, hi_idx = order[:best_k], order[best_k:]
    minority = lo_idx if len(lo_idx) <= len(hi_idx) else hi_idx
    majority = hi_idx if minority is lo_idx else lo_idx
    gap_st = abs(float(np.median(st[hi_idx]) - np.median(st[lo_idx])))
    share = len(minority) / len(st)

    # If we know this speaker's own pitch range, a voice outside it is stronger evidence.
    outside = 0.0
    if base.voiceprint:
        _, p10, p90 = base.voiceprint
        m = float(np.median(st[minority]))
        outside = max(p10 - m, m - p90, 0.0)

    x = (gap_st - 5.0) / 1.2 + 0.4 * outside
    p = sigmoid(x)
    if share < 0.15 or len(minority) < 2:
        p *= 0.3
    quieter = float(np.mean(db[minority]) - np.mean(db[majority]))
    if quieter < -2:
        p = min(0.97, p + 0.05)
    spans = _merge_spans([(wins[i]["start"], wins[i]["end"]) for i in sorted(minority)])
    why = [f"two pitch groups {gap_st:.1f} semitones apart",
           f"other voice in {share:.0%} of speech" + (", quieter" if quieter < -2 else "")]
    if outside > 0:
        why.append(f"{outside:.1f} st outside this speaker's own range")

    # Optional voiceprint check (voices.py; Docker only): two people can share a pitch range, but
    # not a voice. It can only add evidence: the pitch path above decides when the model is absent.
    vs = voices.split(f.audio, f.sr, f.segments) if f.audio.size else None
    # A voiceprint from under a second of speech is too noisy to stand on (the one false alarm in
    # bench/second_voice.py came from a 0.8 s piece), so a shorter aside is left to the pitch path.
    if vs is not None and vs["share"] >= 0.08 and sum(b - a for a, b in vs["spans"]) >= 1.0:
        pv = sigmoid((0.5 - vs["cos"]) / 0.06)
        if pv > p:
            p = pv
            spans = _merge_spans(vs["spans"])
            why = [f"two different voices (voiceprint match {vs['cos']:.2f})",
                   f"other voice in {vs['share']:.0%} of speech"]
    return Signal("second_voice", p, "second_voice" if p >= 0.5 else "single_speaker", why,
                  spans if p >= 0.5 else [])


def _merge_spans(spans: list[tuple[float, float]], gap: float = 0.6) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for a, b in sorted(spans):
        if out and a - out[-1][1] <= gap:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


# --------------------------------------------------------------------------- main

def analyze(f: Features, base: Baseline, transcript: str = "", words: list[dict] | None = None) -> Analysis:
    toks = lx.tokens(transcript)
    sig: dict[str, Signal] = {}

    if f.speech_time < 0.4 or f.voiced_frames < 15:
        return Analysis("too_short", base.level, transcript, {}, [], 0.0, {}, f.summary())

    quality = "noisy" if f.dynamic_range < 15 else "ok"
    k_noise = 0.6 if quality == "noisy" else 1.0
    k_base = {"personal": 1.0, "session": 0.9, "population": 0.75}[base.level]

    # Find any second voice first, so the main speaker is measured on their own windows only.
    second = _second_voice(f, base)
    second.p = _shrink(second.p, k_noise)
    main_st, main_range = f.f0_median, f.f0_range
    if second.p >= 0.5 and second.spans:
        keep = ~np.isnan(f.st)
        for a0, a1 in second.spans:
            keep &= ~((f.times >= a0) & (f.times <= a1))
        if keep.sum() >= 15:
            ms = f.st[keep]
            main_st = float(np.median(ms))
            main_range = float(np.percentile(ms, 90) - np.percentile(ms, 10))

    z = {
        "pitch": base.z("f0_median", main_st),
        "pitch_range": base.z("f0_range", main_range),
        "loudness": base.z("intensity_mean", f.intensity_mean),
        "pace": base.z("articulation_rate", f.articulation_rate),
        "pause_ratio": base.z("pause_ratio", f.pause_ratio),
        "mean_pause": base.z("mean_pause", f.mean_pause) if f.n_pauses else -0.5,
        "jitter": base.z("jitter", f.jitter),
    }
    # Loudness after peak-normalisation only means something relative to the same speaker,
    # so without a personal or session baseline it barely counts.
    w_loud = 0.3 if base.level != "population" else 0.1
    # Absolute pitch says who is speaking (age, sex) far more than how they feel. Against wide
    # population priors a deep voice would read as drained and a high one as excited, so pitch
    # height only counts once lehja knows this speaker's own normal.
    w_pitch = 0.3 if base.level != "population" else 0.05
    arousal = float(np.clip(w_pitch * z["pitch"] + w_loud * z["loudness"] + 0.2 * z["pace"]
                            + 0.2 * z["pitch_range"], -4, 4))

    # 1. Question vs statement (the Hindi polar-question gap), from four cues on the ending:
    #    the end against the body (final_delta), the end against this sentence's own downward
    #    drift (final_resid), the slope of the last stretch, and the largest late climb (which
    #    also catches a rise that falls back at the very end). Each is capped so no single
    #    measurement, or one bad pitch frame, can decide alone.
    rise, fall = base.mean("question_rise"), base.mean("statement_fall")
    mid = (rise + fall) / 2
    scale = max((rise - fall) / 4, 0.6)
    cap = lambda v: max(-3.0, min(3.0, v))  # noqa: E731
    c_delta = cap((f.final_delta - mid) / scale)
    c_resid = cap((f.final_resid - 0.35) / 0.35)
    c_slope = cap((f.final_slope - 0.5) / 1.5)
    c_climb = cap((f.tail_rise - 0.35) / 0.35)
    # a personal baseline makes the plain end movement trustworthy, so it leads; without one the
    # shape cues (which do not depend on knowing the speaker) carry more of the weight
    w = (0.6, 0.18, 0.11, 0.11) if base.level == "personal" else (0.42, 0.26, 0.16, 0.16)
    x = 2.2 * (w[0] * c_delta + w[1] * c_resid + w[2] * c_slope + w[3] * c_climb)
    why = [f"voice {'rises' if f.final_delta > 0 else 'falls'} {abs(f.final_delta):.1f} st at the end "
           f"(your question rise {rise:+.1f}, statement fall {fall:+.1f})"]
    if abs(f.final_resid) >= 0.5:
        why.append(f"ends {abs(f.final_resid):.1f} st {'above' if f.final_resid > 0 else 'below'} the sentence's own downward line")
    if f.tail_rise >= 1.0 and f.final_delta < f.tail_rise - 0.5:
        why.append(f"climbs {f.tail_rise:.1f} st near the end, then eases")
    # a creaky, fading ending is how statements end; questions keep the voice going
    if f.creak_end >= 0.45 and f.tail_rise < 1.0:
        x -= 0.6
        why.append("the voice creaks and fades at the end")
    # A rise-fall question: the whole line is lifted well above this speaker's own normal, the
    # peak comes late and near the top of the line, and only the last syllable falls. The
    # falling end then belongs to the question tune, not to a statement. Pitch height only
    # means something once lehja knows the speaker, so this needs a personal or learned baseline.
    if base.level != "population":
        sd0 = base.sd("f0_median")
        z_line = (f.f0_median - base.mean("f0_median")) / sd0
        z_peak = (f.late_peak - base.mean("f0_median")) / sd0
        if z_line >= 2.5 and z_peak >= 3.5 and f.late_peak >= f.f0_p90 - 1.0 and x < 1.0:
            strength = min(z_line - 2.5, z_peak - 3.5, 1.5)
            x = max(x, 1.0 + 1.2 * strength)
            why.append(f"the whole line sits {f.f0_median - base.mean('f0_median'):.1f} st above your usual pitch "
                       "and peaks late before the last syllable falls: a rise-fall question tune")
    kind = "polar"
    if toks and (toks[0] in {"kya", "क्या"} or toks[-1] in {"na", "naa", "ना"}):
        x += 1.5
        why.append("question marker word")
    if any(t in lx.WH_WORDS and t not in {"kya", "क्या"} for t in toks):
        x = max(x, 2.0)
        kind = "wh"
        why.append("question word")
    p = _shrink(sigmoid(x), k_noise)
    sig["question"] = Signal("question", p, f"{kind}_question" if p >= 0.5 else "statement", why)

    # 2. Hesitation / uncertainty
    fillers = lx.count_in(toks, lx.FILLERS)
    hedges = lx.phrases_in(transcript, lx.HEDGES)
    x = (0.8 * z["pause_ratio"] + 0.5 * z["mean_pause"] - 0.3 * z["pace"]
         + 0.8 * fillers + 1.2 * len(hedges) - 1.2)
    why = []
    if z["pause_ratio"] > 0.8:
        why.append(f"pausing more than usual ({f.pause_ratio:.0%} of the time)")
    if z["pace"] < -0.8:
        why.append("speaking slower than usual")
    if fillers:
        why.append(f"{fillers} filler word(s)")
    if hedges:
        why.append("hedge: " + ", ".join(hedges))
    p = _shrink(_shrink(sigmoid(x), k_base), k_noise)
    sig["hesitation"] = Signal("hesitation", p, "hesitant" if p >= 0.5 else "fluent", why)

    # 3. Arousal states: flat/resigned vs heated
    # flat: low energy, a narrow tune, and slow, pausing delivery. Slowness is what separates a
    # drained answer from a plain calm one, so it counts on its own as well as inside arousal.
    p_flat = _shrink(sigmoid(2.0 * (-arousal - 0.8) + 1.0 * (-z["pitch_range"] - 0.6)
                             + 0.7 * (-z["pace"] - 0.8) + 0.3 * (z["pause_ratio"] - 0.5)), k_base * k_noise)
    p_heat = _shrink(sigmoid(2.0 * (arousal - 1.0) + (0.5 if base.level != "population" else 0.1)
                             * (z["loudness"] - 1.0)), k_base * k_noise)
    sig["flat"] = Signal("flat", p_flat, "flat_resigned" if p_flat >= 0.5 else "normal",
                         ([f"low energy, narrow pitch ({f.f0_range:.1f} st)"] + ([f"slow ({f.articulation_rate:.1f} syllables a second)"] if z["pace"] < -0.8 else [])) if p_flat >= 0.5 else [])
    sig["heated"] = Signal("heated", p_heat, "heated" if p_heat >= 0.5 else "calm",
                           ["louder, higher and faster than usual"] if p_heat >= 0.5 else [])

    # 4. Words vs voice disagreement (sarcasm / resignation)
    val = lx.lexical_valence(toks)
    if val > 0:
        p = val * max(p_flat, p_heat)
        label = "sarcastic" if p_heat > p_flat else "resigned"
        sig["mismatch"] = Signal("mismatch", p, label if p >= 0.5 else "consistent",
                                 [f"positive words, {label} voice"] if p >= 0.5 else [])
    else:
        sig["mismatch"] = Signal("mismatch", 0.0, "consistent", [])

    # 5. Haan-types: what kind of "yes" is this? ("nahi ji" has a yes-word but is a no.)
    if lx.count_in(toks, lx.AGREE) and lx.polarity(transcript) != "no":
        p_conf = max(sig["question"].p if sig["question"].label.endswith("question") else 0.0,
                     0.9 if hedges else 0.0)
        p_rel = max(sig["hesitation"].p, p_flat)
        if p_conf >= 0.6:
            sig["agreement"] = Signal("agreement", p_conf, "confused",
                                      ["'yes' said like a question or with doubt"])
        elif p_rel >= 0.55:
            sig["agreement"] = Signal("agreement", p_rel, "reluctant",
                                      ["'yes' said slowly or flatly, not a clear yes"])
        else:
            sig["agreement"] = Signal("agreement", 1 - p_rel, "sincere", ["clear, steady yes"])

    # 6. Second voice in the background
    sig["second_voice"] = second

    # 7. Script reading: speech far MORE regular than this person's own spontaneous rhythm.
    if f.speech_time >= 4.0 and len(f.segments) >= 4 and f.n_pauses >= 3:
        z_seg = base.z("segment_cv", f.segment_cv)  # negative = more even than usual
        z_pau = base.z("pause_cv", f.pause_cv)
        x = -0.9 * z_seg - 0.9 * z_pau - 0.4 * z["pitch_range"] - 0.5 * fillers - 2.5
        why = []
        if z_seg < -1:
            why.append("speech runs far more even than their normal")
        if z_pau < -1:
            why.append("pauses far more regular than their normal")
        if z["pitch_range"] < -0.5:
            why.append("monotone delivery")
        p = min(0.9, _shrink(sigmoid(x), k_base * k_noise))
        sig["scripted"] = Signal("scripted", p, "reading" if p >= 0.55 else "spontaneous",
                                 why if p >= 0.55 else [])

    # 8. Code-switching under stress (experimental)
    mix = lx.script_mix(transcript)
    if 0.2 < mix < 0.8 and arousal > 0.8:
        sig["code_switch"] = Signal("code_switch", 0.6, "stress_switch",
                                    [f"mixing languages ({mix:.0%} Latin) while stressed"])

    # Words that point to a mis-sold or risky situation
    risks = lx.phrases_in(transcript, lx.RISK_PHRASES)
    if risks:
        sig["risk_phrase"] = Signal("risk_phrase", 0.9, "risk", ["said: " + ", ".join(risks)])

    words_out = _align_words(f, transcript, words)
    _emphasis(f, base, words_out, final_rise=sig["question"].p >= 0.5)

    return Analysis(quality, base.level, transcript, sig, words_out, arousal, z, f.summary())


def frustration(a: Analysis) -> float:
    """Per-turn frustration score used for the conversation arc."""
    if not a.signals:
        return 0.0
    # Strain lives in the voice. An unsure yes ("haan lagta hai") is confusion, not strain,
    # so it counts for little; a reluctant, worn-down yes counts fully.
    ag = a.signals.get("agreement")
    ag_w = {"reluctant": 0.3, "confused": 0.1}.get(ag.label, 0.0) if ag else 0.0
    return float(min(1.0, 0.45 * a.get("heated") + 0.25 * a.get("flat") + 0.2 * a.get("hesitation")
                     + ag_w * (ag.p if ag else 0.0)))


def arc(history: list[float]) -> dict:
    """Is frustration building across turns? Lets an agent act before the blow-up."""
    if len(history) < 3:  # one hard answer is a moment, not an arc
        return {"trend": 0.0, "escalating": False, "level": round(history[-1], 3) if history else 0.0}
    recent = history[-3:]
    trend = float(np.polyfit(range(len(recent)), recent, 1)[0])
    return {"trend": round(trend, 3), "level": round(recent[-1], 3),
            "escalating": trend > 0.12 and recent[-1] > 0.45}
