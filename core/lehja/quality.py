"""Take quality: is this recording good enough to measure a voice from?

Run on every calibration line before it is accepted, and reported with every analysis.
A baseline learned from a clipped, whispered or noisy take would make every later
signal wrong, so calibration asks for a retake instead of quietly learning from it.
Each issue says what happened and what to do, in plain words.
"""

from __future__ import annotations

from .features import Features

# minimum seconds of speech per kind of take
MIN_SPEECH = {"neutral": 1.2, "question": 0.9, "emphasis": 1.2, "free": 6.0, "turn": 0.4}


def assess(levels: dict, f: Features, kind: str = "turn") -> dict:
    """levels: audio.level_stats on the raw take. f: features of the normalised take."""
    issues: list[dict] = []

    def add(code: str, text: str, retake: bool) -> None:
        issues.append({"code": code, "text": text, "retake": retake})

    if levels["clipped"] > 0.002:
        add("clipping", "The sound distorted because it was too loud. Move back a little from the microphone.", True)
    # Judge the take by how far the voice stands above the room, not by how loud it is. A talker
    # 1.5 m from a phone arrives 10 to 15 dB quieter than one holding it to their mouth, and after
    # normalising that costs nothing, as long as the room's own sound stays well below the voice.
    # Only a take near the floor of what a microphone can deliver is sent back for level alone.
    snr = levels.get("snr_db", 99)
    if levels["speech_dbfs"] < -55 or snr < 8:
        add("too_quiet", "lehja could barely hear you over the room. Speak up a little or come closer.", True)
    elif levels["speech_dbfs"] < -45 and snr < 20:
        add("quiet", "A little far or faint. It will work; a bit closer or louder is better.", False)

    need = MIN_SPEECH.get(kind, 0.4)
    if f.speech_time < need:
        hard = kind != "free" or f.speech_time < 3.0
        what = "Keep talking for about 15 seconds." if kind == "free" else "Say the whole line, then let go."
        add("too_short", f"Only {f.speech_time:.1f} s of speech came through. {what}", hard)
    if f.voiced_frames < 40:
        add("no_pitch", "lehja could not hear a voice tune in that take. Speak in your normal voice, not a whisper.", True)
    elif 8 <= snr < 15:   # measured on the untrimmed take: speech against the room
        add("noisy", "There is a lot of background sound. A quieter spot makes every later signal more reliable.",
            kind != "turn" and snr < 12)

    if kind == "question" and f.voiced_frames >= 40 and f.final_delta <= 0.5:
        add("no_rise", "Your voice did not rise at the end. Ask it as a question and let the last word go up.", True)
    if kind == "neutral" and f.final_delta > 2.5:
        add("rose", "Your calm line rose at the end, like a question. Say it as plain news, settling at the end.", True)

    hz = 100 * 2 ** (f.f0_median / 12) if f.voiced_frames else 0
    return {
        "ok": not any(i["retake"] for i in issues),
        "issues": issues,
        "stats": {"speech_seconds": round(f.speech_time, 2), "pitch_hz": round(hz),
                  "end_movement_st": round(f.final_delta, 1), "speech_dbfs": levels["speech_dbfs"],
                  "peak": levels["peak"], "clipped": levels["clipped"], "signal_to_room_db": levels.get("snr_db")},
    }
