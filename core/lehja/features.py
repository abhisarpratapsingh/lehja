"""Tier 0: raw voice measurements.

Pitch is measured in semitones relative to 100 Hz so that "how much higher"
means the same thing for a deep male voice and a high female voice.
Speech/pause detection uses intensity relative to the loudest part of the
clip, so it adapts to quiet microphones.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import parselmouth
from parselmouth.praat import call

PITCH_FLOOR = 75.0
PITCH_CEILING = 500.0
STEP = 0.01  # 10 ms analysis frames
MIN_PAUSE = 0.20  # silences shorter than this are just articulation gaps


def hz_to_st(f0: np.ndarray) -> np.ndarray:
    return 12.0 * np.log2(np.maximum(f0, 1e-6) / 100.0)


@dataclass
class Segment:
    start: float
    end: float

    @property
    def dur(self) -> float:
        return self.end - self.start


@dataclass
class Features:
    duration: float
    speech_time: float
    # pitch (semitones re 100 Hz)
    f0_median: float
    f0_p10: float
    f0_p90: float
    f0_range: float
    f0_sd: float
    final_delta: float  # end-of-utterance pitch movement (st); + = rising
    final_slope: float  # st per second over the last voiced stretch
    # loudness
    intensity_mean: float
    intensity_sd: float
    dynamic_range: float  # p95 - p10 of intensity, a rough signal-to-noise proxy
    # timing
    syllables: int
    articulation_rate: float  # syllables per second of speech
    speech_rate: float  # syllables per second overall
    n_pauses: int
    pause_ratio: float  # pause time / (speech + pause time) inside the utterance
    mean_pause: float
    longest_pause: float
    segment_cv: float  # variation of speech-run lengths (low = metronomic)
    pause_cv: float
    # voice quality
    jitter: float
    shimmer: float
    voiced_frames: int
    # fifth pass: more of the voice, each one explainable on its own
    hnr: float = 0.0  # harmonics-to-noise ratio, dB: low = breathy or rough voice
    cpps: float = 0.0  # smoothed cepstral peak prominence, dB: how clearly periodic the voice is
    spectral_tilt: float = 0.0  # dB, energy 1-4 kHz minus 0-1 kHz: more negative = softer, laxer voice
    final_db_delta: float = 0.0  # loudness of the last 0.3 s of speech minus the body, dB
    decl_slope: float = 0.0  # declination: st per second across the body of the utterance
    final_resid: float = 0.0  # where the end sits against the body's own declination line, st
    tail_rise: float = 0.0  # largest climb inside the last 0.6 s, st (catches a rise then a fall)
    creak_end: float = 0.0  # share of the final 0.3 s of speech that is irregular or unvoiced
    npvi: float = 0.0  # normalised pairwise variability of syllable intervals: rhythm
    f0_sd_body: float = 0.0  # pitch movement around the body's own line, st
    late_peak: float = 0.0  # highest smoothed pitch in the last 0.7 s of voicing, st re 100 Hz
    # tracks kept for detectors
    times: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    st: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    int_times: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    intensity: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    segments: list[Segment] = field(repr=False, default_factory=list)
    nuclei: list[float] = field(repr=False, default_factory=list)
    audio: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))  # for voices.split
    sr: int = 16000

    def summary(self) -> dict:
        keys = [
            "duration", "speech_time", "f0_median", "f0_range", "f0_sd", "final_delta",
            "final_slope", "intensity_mean", "dynamic_range", "syllables",
            "articulation_rate", "speech_rate", "n_pauses", "pause_ratio", "mean_pause",
            "longest_pause", "segment_cv", "pause_cv", "jitter", "shimmer", "voiced_frames",
            "hnr", "cpps", "spectral_tilt", "final_db_delta", "decl_slope", "final_resid", "tail_rise",
            "creak_end", "npvi", "f0_sd_body", "late_peak",
        ]
        out = {}
        for k in keys:
            v = getattr(self, k)
            out[k] = round(float(v), 4) if isinstance(v, (float, np.floating)) else int(v)
        return out


def _speech_segments(int_times: np.ndarray, intensity: np.ndarray) -> list[Segment]:
    """Speech = frames within 25 dB of the loud end of the clip."""
    if intensity.size == 0:
        return []
    ceiling = np.percentile(intensity, 95)
    floor = np.percentile(intensity, 10)
    threshold = max(ceiling - 25.0, floor + 0.35 * (ceiling - floor))
    speech = intensity > threshold
    segs: list[Segment] = []
    start = None
    for t, s in zip(int_times, speech):
        if s and start is None:
            start = t
        elif not s and start is not None:
            segs.append(Segment(start, t))
            start = None
    if start is not None:
        segs.append(Segment(start, float(int_times[-1])))
    # merge gaps shorter than MIN_PAUSE, drop blips shorter than 60 ms
    merged: list[Segment] = []
    for seg in segs:
        if merged and seg.start - merged[-1].end < MIN_PAUSE:
            merged[-1] = Segment(merged[-1].start, seg.end)
        else:
            merged.append(seg)
    return [s for s in merged if s.dur >= 0.06]


def _dereverb(db: np.ndarray, step: float, rt60: float = 0.5, depth: float = 0.7) -> np.ndarray:
    """Take the room's echo back out of the loudness track before counting syllables.

    Across a room, each syllable's sound keeps ringing for a few hundred milliseconds and fills
    the dip before the next one, so syllables merge and speech measures slower than it was (a
    talker at 1.5 m read as 'slow, drained'). The echo is a decaying copy of what was just said:
    estimate it from the recent past and subtract it in the power domain. Close, dry speech has
    almost no tail, so it is left nearly as it was."""
    if db.size < 3:
        return db
    p = 10 ** (db / 10)
    a = np.exp(-6.9 * step / rt60)
    tail = np.zeros_like(p)
    acc = 0.0
    for i in range(1, p.size):
        acc = a * acc + (1 - a) * p[i - 1]
        tail[i] = acc
    clean = np.maximum(p - depth * tail, 0.03 * p)
    return 10 * np.log10(clean + 1e-12)


def _syllable_nuclei(int_times, intensity, segments, st_times, voiced) -> list[float]:
    """Count syllables as intensity peaks inside voiced speech (de Jong & Wempe style)."""
    if intensity.size < 5:
        return []
    k = 5
    smooth = np.convolve(_dereverb(intensity, float(int_times[1] - int_times[0]) if int_times.size > 1 else STEP),
                         np.ones(k) / k, mode="same")
    peaks = []
    last_t = -1.0
    for i in range(1, len(smooth) - 1):
        if smooth[i] > smooth[i - 1] and smooth[i] >= smooth[i + 1]:
            t = float(int_times[i])
            if not any(s.start <= t <= s.end for s in segments):
                continue
            # prominence: drop of at least 2 dB on both sides within 80 ms
            lo = max(0, i - 8)
            hi = min(len(smooth), i + 9)
            if smooth[i] - smooth[lo:i + 1].min() < 2.0 or smooth[i] - smooth[i:hi].min() < 2.0:
                continue
            # must be voiced
            j = int(np.argmin(np.abs(st_times - t))) if st_times.size else -1
            if j < 0 or not voiced[j]:
                continue
            if t - last_t < 0.09:
                continue
            peaks.append(t)
            last_t = t
    return peaks


def _final_movement(times: np.ndarray, st: np.ndarray, voiced: np.ndarray) -> tuple[float, float]:
    """Pitch movement at the end of the utterance: the question/statement cue."""
    vt = times[voiced]
    vs = st[voiced]
    if vt.size < 8:
        return 0.0, 0.0
    end = vt[-1]
    tail = vs[vt >= end - 0.18]
    body = vs[(vt < end - 0.18) & (vt >= end - 0.60)]
    if tail.size < 3 or body.size < 3:
        return 0.0, 0.0
    delta = float(np.median(tail) - np.median(body))
    sel = vt >= end - 0.45
    if sel.sum() >= 4:
        slope = float(np.polyfit(vt[sel], vs[sel], 1)[0])
    else:
        slope = 0.0
    return delta, slope


def _shape(times: np.ndarray, st: np.ndarray, voiced: np.ndarray) -> tuple[float, float, float, float]:
    """The ending against the speaker's own line through this sentence.

    Speech drifts down across a sentence (declination). A statement ends on or under that line;
    a question breaks above it. Measuring the end against the line, not against the raw median,
    makes a small rise after a long fall visible. Returns (declination slope, end residual,
    largest climb in the last 0.6 s, pitch sd around the body's line).
    """
    vt, vs = times[voiced], st[voiced]
    if vt.size < 12:
        return 0.0, 0.0, 0.0, 0.0
    end = vt[-1]
    body = vt < end - 0.3
    if body.sum() < 8:
        return 0.0, 0.0, 0.0, 0.0
    a, b = np.polyfit(vt[body], vs[body], 1)
    tail = vt >= end - 0.15
    resid = float(np.median(vs[tail]) - (a * np.median(vt[tail]) + b)) if tail.sum() >= 3 else 0.0
    last = vt >= end - 0.6
    ls = vs[last]
    climb = 0.0
    if ls.size >= 6:
        k = max(2, ls.size // 10)  # smooth a little: a single octave error is not a rise
        sm = np.convolve(ls, np.ones(k) / k, mode="valid")
        climb = float(np.max(sm - np.minimum.accumulate(sm)))
    return float(a), resid, climb, float(np.std(vs[body] - (a * vt[body] + b)))


def _late_peak(times: np.ndarray, st: np.ndarray, voiced: np.ndarray) -> float:
    """The highest point of the last 0.7 s of voicing (lightly smoothed, the final 80 ms left out).

    A rise-fall question climbs to a high peak late in the line and only falls on the last
    syllable; a statement peaks early on its focus word and drifts down. Compared with the
    speaker's own normal, this tells the two apart when the very end of both falls."""
    vt, vs = times[voiced], st[voiced]
    if vt.size < 8:
        return 0.0
    sm = np.convolve(vs, np.ones(5) / 5, mode="same") if vs.size >= 5 else vs
    end = vt[-1]
    w = (vt >= end - 0.7) & (vt < end - 0.08)
    return float(np.max(sm[w])) if w.any() else float(np.median(vs))


def _voice_quality(snd, segments) -> tuple[float, float, float]:
    """HNR (dB), CPPS (dB) and spectral tilt (dB) over speech. Zeros when Praat cannot measure."""
    hnr = cpps = tilt = 0.0
    try:
        hv = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=PITCH_FLOOR).values[0]
        hv = hv[hv > -100]
        hnr = float(np.median(hv)) if hv.size else 0.0
    except Exception:  # noqa: BLE001
        pass
    try:
        pcg = call(snd, "To PowerCepstrogram", 60, 0.01, 5000, 50)  # 10 ms frames: same value, 5x faster
        cpps = float(call(pcg, "Get CPPS", "yes", 0.02, 0.0005, 60, 330, 0.05, "Parabolic", 0.001, 0.05,
                          "Exponential decay", "Least squares"))  # "Robust slow" costs ~40 s
    except Exception:  # noqa: BLE001
        pass
    try:
        y = snd.values[0]
        sr = snd.sampling_frequency
        mask = np.zeros(y.size, dtype=bool)
        for s in segments:
            mask[int(s.start * sr):int(s.end * sr)] = True
        x = y[mask] if mask.sum() > 512 else y
        spec = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
        fr = np.fft.rfftfreq(x.size, 1 / sr)
        lo = spec[(fr >= 50) & (fr < 1000)].sum()
        hi = spec[(fr >= 1000) & (fr < min(4000, sr / 2))].sum()
        tilt = float(10 * np.log10((hi + 1e-12) / (lo + 1e-12)))
    except Exception:  # noqa: BLE001
        pass
    fin = lambda v: v if np.isfinite(v) else 0.0  # noqa: E731
    return fin(hnr), fin(cpps), fin(tilt)


def _end_energy(int_times, intensity, segments) -> float:
    """Loudness of the last 0.3 s of speech minus the speech before it (dB). Statements fade."""
    if not segments:
        return 0.0
    end = segments[-1].end
    sp = np.zeros_like(intensity, dtype=bool)
    for s in segments:
        sp |= (int_times >= s.start) & (int_times <= s.end)
    tail = sp & (int_times >= end - 0.3)
    body = sp & (int_times < end - 0.3)
    if tail.sum() < 5 or body.sum() < 5:
        return 0.0
    return float(np.mean(intensity[tail]) - np.mean(intensity[body]))


def _creak_end(times, voiced, st, segments) -> float:
    """Share of the final 0.3 s of speech that is unvoiced or far below the speaker's pitch."""
    if not segments:
        return 0.0
    end = segments[-1].end
    sel = (times >= end - 0.3) & (times <= end)
    if sel.sum() < 5 or not voiced.any():
        return 0.0
    med = float(np.median(st[voiced]))
    rough = ~voiced[sel] | (np.where(voiced[sel], st[sel], med) < med - 7)
    return float(rough.mean())


def _npvi(nuclei: list[float]) -> float:
    """Normalised pairwise variability index of syllable intervals (Grabe and Low, 2002)."""
    iv = np.diff(nuclei)
    iv = iv[iv < 0.6]  # an interval across a pause is not rhythm
    if iv.size < 3:
        return 0.0
    return float(100 * np.mean([abs(a - b) / ((a + b) / 2) for a, b in zip(iv, iv[1:])]))


def _cv(x: list[float]) -> float:
    if len(x) < 2:
        return 0.0
    m = float(np.mean(x))
    return float(np.std(x) / m) if m > 1e-6 else 0.0


def extract(y: np.ndarray, sr: int) -> Features:
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)
    duration = float(snd.get_total_duration())

    pitch = snd.to_pitch(time_step=STEP, pitch_floor=PITCH_FLOOR, pitch_ceiling=PITCH_CEILING)
    f0 = pitch.selected_array["frequency"]
    times = pitch.xs()
    voiced = f0 > 0
    st = np.where(voiced, hz_to_st(f0), np.nan)

    inten = snd.to_intensity(minimum_pitch=PITCH_FLOOR, time_step=STEP)
    int_times = inten.xs()
    intensity = inten.values[0]

    segments = _speech_segments(int_times, intensity)
    speech_time = float(sum(s.dur for s in segments))

    vs = st[voiced]
    if vs.size:
        f0_median = float(np.median(vs))
        f0_p10, f0_p90 = (float(v) for v in np.percentile(vs, [10, 90]))
        f0_sd = float(np.std(vs))
    else:
        f0_median = f0_p10 = f0_p90 = f0_sd = 0.0

    final_delta, final_slope = _final_movement(times, np.nan_to_num(st), voiced)

    in_speech = np.zeros_like(intensity, dtype=bool)
    for s in segments:
        in_speech |= (int_times >= s.start) & (int_times <= s.end)
    sp_int = intensity[in_speech] if in_speech.any() else intensity
    intensity_mean = float(np.mean(sp_int)) if sp_int.size else 0.0
    intensity_sd = float(np.std(sp_int)) if sp_int.size else 0.0
    dynamic_range = float(np.percentile(intensity, 95) - np.percentile(intensity, 10)) if intensity.size else 0.0

    nuclei = _syllable_nuclei(int_times, intensity, segments, times, voiced)
    syllables = len(nuclei)

    pauses = [b.start - a.end for a, b in zip(segments, segments[1:])]
    pauses = [p for p in pauses if p >= MIN_PAUSE]
    pause_time = float(sum(pauses))
    span = speech_time + pause_time

    jitter = shimmer = 0.0
    try:
        pp = call(snd, "To PointProcess (periodic, cc)", PITCH_FLOOR, PITCH_CEILING)
        jitter = float(call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3))
        shimmer = float(call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
    except Exception:
        pass
    jitter = 0.0 if not np.isfinite(jitter) else jitter
    shimmer = 0.0 if not np.isfinite(shimmer) else shimmer

    decl, resid, climb, body_sd = _shape(times, np.nan_to_num(st), voiced)
    hnr, cpps, tilt = _voice_quality(snd, segments)

    return Features(
        hnr=hnr, cpps=cpps, spectral_tilt=tilt,
        final_db_delta=_end_energy(int_times, intensity, segments),
        decl_slope=decl, final_resid=resid, tail_rise=climb,
        creak_end=_creak_end(times, voiced, st, segments),
        npvi=_npvi(nuclei), f0_sd_body=body_sd,
        late_peak=_late_peak(times, np.nan_to_num(st), voiced),
        duration=duration,
        speech_time=speech_time,
        f0_median=f0_median,
        f0_p10=f0_p10,
        f0_p90=f0_p90,
        f0_range=f0_p90 - f0_p10,
        f0_sd=f0_sd,
        final_delta=final_delta,
        final_slope=final_slope,
        intensity_mean=intensity_mean,
        intensity_sd=intensity_sd,
        dynamic_range=dynamic_range,
        syllables=syllables,
        articulation_rate=syllables / speech_time if speech_time > 0 else 0.0,
        speech_rate=syllables / span if span > 0 else 0.0,
        n_pauses=len(pauses),
        pause_ratio=pause_time / span if span > 0 else 0.0,
        mean_pause=float(np.mean(pauses)) if pauses else 0.0,
        longest_pause=float(max(pauses)) if pauses else 0.0,
        segment_cv=_cv([s.dur for s in segments]),
        pause_cv=_cv(pauses),
        jitter=jitter,
        shimmer=shimmer,
        voiced_frames=int(voiced.sum()),
        times=times,
        st=st,
        int_times=int_times,
        intensity=intensity,
        segments=segments,
        nuclei=nuclei,
        audio=np.asarray(y, dtype=np.float32),
        sr=int(sr),
    )


def window_features(f: Features, win: float = 0.5) -> list[dict]:
    """Per-window pitch and loudness inside speech, for speaker clustering and baselines."""
    out = []
    for seg in f.segments:
        t = seg.start
        while t + win * 0.6 <= seg.end:
            a, b = t, min(t + win, seg.end)
            sel = (f.times >= a) & (f.times < b) & ~np.isnan(f.st)
            isel = (f.int_times >= a) & (f.int_times < b)
            if sel.sum() >= 8 and isel.any():
                out.append({
                    "start": float(a), "end": float(b),
                    "st": float(np.median(f.st[sel])),
                    "st_sd": float(np.std(f.st[sel])),
                    "db": float(np.mean(f.intensity[isel])),
                })
            t += win
    return out
