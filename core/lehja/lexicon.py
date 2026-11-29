"""Bharat pragmatics lexicon: words whose meaning depends on how they are said.

Covers Hindi in Devanagari and romanised Hinglish, since browser speech
recognition returns either. Small on purpose: the voice does the heavy lifting,
the words only tell us *where* to look.
"""

from __future__ import annotations

import re

AGREE = {"haan", "han", "haa", "ha", "ji", "haanji", "hanji", "theek", "thik", "ok", "okay",
         "sahi", "bilkul", "accha", "acha", "hmm", "हाँ", "हां", "हा", "जी", "ठीक", "सही",
         "बिल्कुल", "अच्छा", "ओके"}
FILLERS = {"umm", "um", "uh", "hmm", "matlab", "woh", "wo", "yaani", "aa", "uhh", "मतलब", "वो",
           "यानी", "अं", "उम्म", "हम्म"}
HEDGES = ["pata nahi", "shayad", "lagta hai", "maybe", "sure nahi", "yaad nahi", "samajh nahi",
          "पता नहीं", "शायद", "लगता है", "याद नहीं", "समझ नहीं"]
WH_WORDS = {"kya", "kab", "kahan", "kyun", "kyon", "kaun", "kaise", "kitna", "kitne", "kitni",
            "kaunsa", "क्या", "कब", "कहाँ", "कहां", "क्यों", "कौन", "कैसे", "कितना", "कितने", "कितनी"}
TAG_QUESTION = {"na", "naa", "hai na", "na?", "ना", "है ना"}
POSITIVE = {"badhiya", "badiya", "accha", "acha", "mast", "shukriya", "dhanyavad", "great",
            "perfect", "wonderful", "zabardast", "khush", "बढ़िया", "अच्छा", "मस्त", "शुक्रिया",
            "धन्यवाद", "ज़बरदस्त", "खुश"}
NEGATIVE = {"bekaar", "bekar", "ghatiya", "pareshan", "gussa", "problem", "dikkat", "dhokha",
            "galat", "nahi", "बेकार", "घटिया", "परेशान", "गुस्सा", "दिक्कत", "धोखा", "गलत"}
# Phrases that mean a person may be at risk whatever their tone: a mis-sold product,
# someone else deciding for them, a bribe, a dangerous symptom, a shared PIN.
RISK_PHRASES = ["fd jaisa", "fd hai", "fixed deposit", "double ho", "guaranteed", "loan ke liye zaroori",
                "loan ke liye", "bhaiya ne bola", "unhone bola", "sir ne bola", "otp",
                "एफडी", "डबल", "गारंटी", "लोन के लिए", "उन्होंने बोला", "भैया ने बोला",
                # civic
                "paise maange", "rishwat", "kharcha pani", "suvidha shulk", "पैसे मांगे", "रिश्वत",
                # health
                "seene mein dard", "saans phool", "goli band", "chakkar aa", "सीने में दर्द", "सांस फूल",
                "गोली बंद", "चक्कर आ",
                # money and identity
                "pin bata", "pin share", "पिन बता"]

_TOKEN = re.compile(r"[\wऀ-ॿ]+", re.UNICODE)

# Words that say "no". A clear no is never consent, whatever the tone.
DENY = {"nahi", "nahin", "nahee", "nai", "nhi", "no", "nope", "mat", "नहीं", "नही", "मत"}  # not "na": that is a tag question
# "nahi" inside these is not a refusal: "koi dikkat nahi" means all is well.
NOT_A_REFUSAL = ["koi dikkat nahi", "koi problem nahi", "koi baat nahi", "dikkat nahi hai",
                 "कोई दिक्कत नहीं", "कोई बात नहीं", "कोई समस्या नहीं"]


def tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text or "")]


def count_in(toks: list[str], vocab: set[str]) -> int:
    return sum(1 for t in toks if t in vocab)


def phrases_in(text: str, phrases: list[str]) -> list[str]:
    """Phrases found on word boundaries, so 'otp' does not match inside another word."""
    low = " " + " ".join(tokens(text)) + " "
    return [p for p in phrases if " " + " ".join(tokens(p)) + " " in low]


def polarity(text: str) -> str:
    """What the words alone answer: 'yes', 'no' or 'unclear'.

    Hedges ('pata nahi') are unclear, not a refusal. Otherwise the first yes or no word
    decides: "nahi ji, maine nahi liya" is no, "haan, koi dikkat nahi" is yes.
    """
    if phrases_in(text, HEDGES):
        return "unclear"
    low = " " + " ".join(tokens(text)) + " "
    for p in NOT_A_REFUSAL:
        low = low.replace(" " + " ".join(tokens(p)) + " ", " ok ")
    for t in low.split():
        if t in DENY:
            return "no"
        if t in AGREE and t not in FILLERS:
            return "yes"
    return "unclear"


def lexical_valence(toks: list[str]) -> float:
    """-1..+1 from simple word counts. Negation ('nahi') is treated as negative."""
    pos = count_in(toks, POSITIVE)
    neg = count_in(toks, NEGATIVE)
    if pos + neg == 0:
        return 0.0
    return (pos - neg) / (pos + neg)


def script_mix(text: str) -> float:
    """Share of Latin-script tokens: a rough code-switching indicator."""
    toks = _TOKEN.findall(text or "")
    if not toks:
        return 0.0
    latin = sum(1 for t in toks if re.match(r"^[A-Za-z]", t))
    return latin / len(toks)
