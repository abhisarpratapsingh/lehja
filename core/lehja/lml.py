"""LML: Lehja Markup Language.

Text-to-speech has SSML to tell machines *how to speak*. LML tells machines
*how we spoke*. It wraps the transcript with tags an LLM can read directly,
and every tag points back to a time span in the audio.
"""

from __future__ import annotations

from html import escape

from . import lexicon as lx
from .detectors import Analysis

THRESHOLD = 0.55
UTTERANCE_TAGS = {
    "question": lambda s: s.label.endswith("question"),
    "hesitation": lambda s: s.label == "hesitant",
    "agreement": lambda s: s.label in ("reluctant", "confused"),
    "mismatch": lambda s: s.label in ("sarcastic", "resigned"),
    "flat": lambda s: s.label == "flat_resigned",
    "heated": lambda s: s.label == "heated",
    "scripted": lambda s: s.label == "reading",
    "code_switch": lambda s: True,
}


def to_lml(a: Analysis, speaker: str | None = None) -> str:
    attrs = f'baseline="{a.baseline_level}" quality="{a.quality}"'
    words_say = lx.polarity(a.transcript)
    if words_say != "unclear":
        attrs += f' words="{words_say}"'  # what the words alone answer; tags below say how
    if speaker:
        attrs += f' speaker="{escape(speaker)}"'
    if a.quality == "too_short":
        return f"<lml {attrs}><unclear/>{escape(a.transcript)}</lml>"

    body = []
    for w in a.words:
        t = escape(w.text)
        body.append(f'<emphasis p="{min(w.emphasis, 1):.2f}">{t}</emphasis>' if w.emphasized else t)
    text = " ".join(body) if body else escape(a.transcript)

    for name, test in UTTERANCE_TAGS.items():
        s = a.signals.get(name)
        if s and s.p >= THRESHOLD and test(s):
            tag = s.label if name in ("agreement", "mismatch", "question") else name
            text = f'<{tag} p="{s.p:.2f}">{text}</{tag}>'

    extras = []
    sv = a.signals.get("second_voice")
    if sv and sv.p >= THRESHOLD:
        for (s0, s1) in sv.spans or [(0, 0)]:
            extras.append(f'<second_voice p="{sv.p:.2f}" t="{s0:.1f}-{s1:.1f}"/>')
    rp = a.signals.get("risk_phrase")
    if rp:
        extras.append(f'<risk_phrase p="{rp.p:.2f}">{escape(rp.why[0][6:])}</risk_phrase>')
    extras.append(f'<state arousal="{a.arousal:+.1f}"/>')
    return f"<lml {attrs}>{text}{''.join(extras)}</lml>"


def llm_hint() -> str:
    """One system-prompt line that makes any LLM LML-aware."""
    return ("User turns arrive as LML. Tags describe HOW the user spoke, measured against "
            "their own normal voice: <polar_question> means they asked, even if the text "
            "reads like a statement; <reluctant>/<confused> mean their 'yes' is not a clear "
            "yes; <hesitation>, <flat> and <heated> describe effort and strain; <second_voice> "
            "means someone else may be prompting them; <risk_phrase> quotes words that need a "
            "careful answer. words=\"yes|no\" is what the text alone says: a tag can turn a yes "
            "into a question or a doubt, but nothing turns a no into a yes. Use tags only to add care (confirm, "
            "slow down, clarify, hand off), never to deny help.")


def to_emotionml(a: Analysis, audio_uri: str = "turn.wav") -> str:
    """Export to W3C EmotionML 1.0 for tools that already speak the standard.

    EmotionML describes emotions; most of what Lehja hears (a question, an unsure yes,
    a second voice) is not an emotion, so those travel in <info> under Lehja's namespace.
    Arousal maps to the standard PAD dimension set (0..1).
    """
    arousal01 = max(0.0, min(1.0, 0.5 + a.arousal / 4))
    sig = []
    for name, s in a.signals.items():
        sig.append(f'<lehja:signal name="{escape(name)}" label="{escape(s.label)}" p="{s.p:.2f}"/>')
    end = float(a.features.get("duration", 0) or 0)
    return (
        '<emotionml version="1.0" xmlns="http://www.w3.org/2009/10/emotionml" '
        'xmlns:lehja="https://github.com/abhisarpratapsingh/lehja/lml" '
        'dimension-set="http://www.w3.org/TR/emotion-voc/xml#pad-dimensions">'
        f'<emotion><dimension name="arousal" value="{arousal01:.2f}"/>'
        f'<reference uri="{escape(audio_uri)}#t=0,{end:.2f}"/>'
        f'<info><lehja:baseline level="{a.baseline_level}"/>'
        f'<lehja:transcript>{escape(a.transcript)}</lehja:transcript>{"".join(sig)}</info>'
        '</emotion></emotionml>'
    )
