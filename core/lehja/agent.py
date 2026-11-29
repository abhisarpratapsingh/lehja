"""Two agents, one script: a transcript-only bot and a Lehja bot.

Fair comparison by design. Both follow the same steps and both scan the
transcript for risky words. Only the Lehja agent also sees HOW things were said.
"""

from __future__ import annotations

import os
import re
import uuid
from dataclasses import asdict, dataclass, field

import yaml

from . import lexicon as lx
from .baseline import Baseline, SessionBaseline
from .detectors import Analysis, arc, frustration
from .lml import to_lml
from .reflex import Reflex

SCENARIO_DIR = os.path.join(os.path.dirname(__file__), "scenarios")


def load_scenario(sid: str) -> dict:
    """Load one scenario by id. Only the ids of the YAML files shipped in scenarios/ are accepted,
    so a crafted id cannot point outside that folder."""
    known = {fn[:-5] for fn in os.listdir(SCENARIO_DIR) if fn.endswith(".yaml")}
    if not isinstance(sid, str) or not re.fullmatch(r"[a-z0-9_]{1,64}", sid) or sid not in known:
        raise KeyError(sid)
    path = os.path.join(SCENARIO_DIR, f"{sid}.yaml")
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# Default lines (Hinglish). Each scenario can override any of them under `lines:`.
LINES = {
    "ended": "Call samaapt ho chuki hai.",
    "thanks": "Dhanyavaad.",
    "text_done": "Aapki policy jaari kar di gayi hai.",
    "text_paused": "Hum policy ko review ke liye rok rahe hain.",
    "question": "Aapne poocha, toh bata doon:",
    "unclear": "Aapka 'haan' mujhe pakka nahi laga.",
    "slow": "Koi jaldi nahi hai.",
    "private": "Kya aap abhi akele aaram se baat kar sakti hain? Yeh faisla sirf aapka hona chahiye.",
    "risk": "Ek zaroori baat saaf kar doon.",
    "handoff": ("Main samajh sakta hoon. Policy abhi jaari nahi hogi. "
                "Hamare adhikari aapko kal call karke aaram se samjhayenge."),
    "lehja_done": "Aapki policy jaari kar di gayi hai.",
    "lehja_paused": "Policy abhi rok rahe hain. Adhikari aapko call karke samjhayenge.",
    "declined": "Theek hai, aapne mana kiya. Hum ise aage nahi badhayenge. Ek adhikari aapse baat karenge.",
    "wrong": "Ek baar phir se samjhata hoon.",
    "check": "Aapki awaaz thaki hui lagi. Ek baar phir bataiye, sach mein sab theek hai?",
}


def contrary(step: dict, transcript: str) -> str | None:
    """The words clearly answer the opposite of what this step needs ('no' to a consent
    question, 'yes' where 'no' is right). Returns 'yes'/'no', or None. Both agents use it:
    understanding a plain no needs no tone at all."""
    expect = str(step.get("expect", "yes"))
    if expect not in ("yes", "no"):
        return None
    ans = lx.polarity(transcript)
    return ans if ans in ("yes", "no") and ans != expect else None


def bare_yes(transcript: str) -> bool:
    """Only yes-words ('haan ji theek hai'): fine for a yes/no step, no answer to 'in your own words...'."""
    toks = lx.tokens(transcript)
    return bool(toks) and all(t in lx.AGREE or t in {"hai", "ji", "to", "toh", "na"} for t in toks)


def answered(step: dict, transcript: str) -> bool:
    """The words alone give this step its answer."""
    expect = str(step.get("expect", "yes"))
    if expect == "open":
        return bool(lx.tokens(transcript)) and not bare_yes(transcript)
    return lx.polarity(transcript) == expect


def reask(step: dict) -> str:
    """A short re-ask: the step's own `reask`, else just the question sentence of `ask`."""
    if step.get("reask"):
        return step["reask"]
    parts = [p.strip() for p in step["ask"].replace("?", "?|").replace(". ", ".|").split("|") if p.strip()]
    qs = [p for p in parts if p.endswith("?")]
    return qs[-1] if qs else step["ask"]


def _on_contrary(s: "Session", bot: "BotState", step: dict, ans: str) -> tuple[str, bool]:
    """Returns (reply, call_over). A consent step stops on a no; a lesson teaches again."""
    L = lines(s.scenario)
    if step.get("on_contrary") == "explain":
        bot.flags.append({"step": step["id"], "reason": f"taught again: said '{ans}', the right answer is '{step.get('expect', 'yes')}'"})
        if bot.stuck(step["id"]):
            bot.flags.append({"step": step["id"], "reason": "no clear answer after repeated tries"})
            bot.done, bot.outcome = True, "paused"
            return L["handoff"], True
        return f"{L['wrong']} {step.get('explain', '')} {reask(step)}".strip(), False
    bot.flags.append({"step": step["id"], "reason": f"declined: said '{ans}' to {step.get('label', step['id']).lower()}"})
    bot.done, bot.outcome = True, "paused"
    return L["declined"], True
SUMMARY_KEYS = ("id", "title", "track", "track_name", "customer", "seller", "situation", "stakes", "order", "moment")


def lines(sc: dict) -> dict:
    return LINES | (sc.get("lines") or {})


def list_scenarios() -> list[dict]:
    out = []
    for fn in sorted(os.listdir(SCENARIO_DIR)):
        if fn.endswith(".yaml"):
            sc = load_scenario(fn[:-5])
            out.append({k: sc.get(k) for k in SUMMARY_KEYS} | {"steps": len(sc["steps"])})
    return sorted(out, key=lambda x: x.get("order") or 99)


@dataclass
class BotState:
    step: int = 0
    done: bool = False
    outcome: str | None = None
    confirmed: list[str] = field(default_factory=list)
    confirmed_on: list[dict] = field(default_factory=list)  # which turn and words each step was recorded from
    flags: list[dict] = field(default_factory=list)
    attempts: dict = field(default_factory=dict)  # unresolved tries per step

    def stuck(self, step_id: str) -> bool:
        """Count an unresolved try; after MAX_TRIES the call goes to a person."""
        self.attempts[step_id] = self.attempts.get(step_id, 0) + 1
        return self.attempts[step_id] >= MAX_TRIES


BLOCKING = ("risk words", "possible coaching", "no clear answer", "declined")


def blocked(bot: "BotState") -> bool:
    """Doubts the agent cleared up during the call (an unsure yes followed by a clear one)
    do not hold anything up. Risk words, coaching and repeated non-answers do."""
    return any(f["reason"].startswith(BLOCKING) for f in bot.flags)


STATE_VERSION = 1
MAX_TRIES = 3  # the same rule for both agents: third unresolved answer on a step, hand to a person


@dataclass
class Session:
    scenario: dict
    speaker_id: str | None
    personal: Baseline | None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    session_base: SessionBaseline = field(default_factory=SessionBaseline)
    text_bot: BotState = field(default_factory=BotState)
    lehja_bot: BotState = field(default_factory=BotState)
    frustration: list[float] = field(default_factory=list)
    turns: list[dict] = field(default_factory=list)
    audio: list[bytes] = field(default_factory=list)

    def baseline(self) -> Baseline:
        return self.personal or self.session_base.current()

    # A call's whole state as plain JSON, so it can live in the browser and travel with each
    # turn. That lets the API run on serverless hosts where no two requests share memory.
    def to_state(self) -> dict:
        slim = lambda t: {"n": t["n"], "transcript": t["transcript"], "lml": t["lml"],  # noqa: E731
                          "analysis": {"signals": t["analysis"].get("signals", {})},
                          "decision": {"fired": t["decision"].get("fired", [])}}
        return {"v": STATE_VERSION, "id": self.id, "scenario_id": self.scenario["id"], "speaker_id": self.speaker_id,
                "personal": self.personal.to_dict() if self.personal else None,
                "session_base": self.session_base.base.to_dict(),
                "text_bot": asdict(self.text_bot), "lehja_bot": asdict(self.lehja_bot),
                "frustration": self.frustration, "turns": [slim(t) for t in self.turns]}

    @classmethod
    def from_state(cls, st: dict) -> "Session":
        if st.get("v") != STATE_VERSION:
            raise ValueError("call state from another version; start the call again")
        sb = SessionBaseline()
        sb.base = Baseline.from_dict(st["session_base"])
        return cls(scenario=load_scenario(st["scenario_id"]), speaker_id=st.get("speaker_id"),
                   personal=Baseline.from_dict(st["personal"]) if st.get("personal") else None,
                   id=st["id"], session_base=sb, text_bot=BotState(**st["text_bot"]),
                   lehja_bot=BotState(**st["lehja_bot"]), frustration=list(st["frustration"]),
                   turns=list(st["turns"]))

    def step(self, bot: BotState) -> dict | None:
        steps = self.scenario["steps"]
        return steps[bot.step] if bot.step < len(steps) else None


def opening(s: Session) -> dict:
    ask = s.scenario["steps"][0]["ask"]
    return {"text_bot": ask, "lehja_bot": ask}


def _text_bot_turn(s: Session, transcript: str) -> str:
    """Transcript only: agrees = confirmed, risky words = pause."""
    bot = s.text_bot
    L = lines(s.scenario)
    if bot.done:
        return L["ended"]
    step = s.step(bot)
    toks = lx.tokens(transcript)
    risks = lx.phrases_in(transcript, lx.RISK_PHRASES)
    if risks:
        bot.flags.append({"step": step["id"], "reason": "risk words: " + ", ".join(risks)})
        reply = step.get("explain", "")
        if bot.stuck(step["id"]):
            bot.done, bot.outcome = True, "paused"
            return L["handoff"]
    elif (ans := contrary(step, transcript)):
        return _on_contrary(s, bot, step, ans)[0]
    elif answered(step, transcript) or (step.get("expect") != "open" and lx.polarity(transcript) == "unclear"
                                        and len(toks) >= 4):
        bot.confirmed.append(step["id"])
        bot.confirmed_on.append({"step": step["id"], "turn": len(s.turns), "words": transcript})
        bot.step += 1
        reply = L["thanks"]
    else:
        reply = step.get("explain", "")
        if bot.stuck(step["id"]):
            bot.done, bot.outcome = True, "paused"
            bot.flags.append({"step": step["id"], "reason": "no clear answer after repeated tries"})
            return L["handoff"]
    nxt = s.step(bot)
    if nxt is None:
        bot.done = True
        bot.outcome = "paused" if blocked(bot) else "issued"
        return f"{reply} {L['text_paused'] if blocked(bot) else L['text_done']}"
    return f"{reply} {nxt['ask'] if nxt is not step else reask(step)}".strip()


def _lehja_bot_turn(s: Session, a: Analysis, decision: dict, arc_info: dict) -> str:
    """Same script, plus Reflex decisions from the tone channel."""
    bot = s.lehja_bot
    L = lines(s.scenario)
    if bot.done:
        return L["ended"]
    step = s.step(bot)
    acts = set(decision["actions"])
    parts: list[str] = []
    advance = True

    if "answer_as_question" in acts:
        parts.append(L["question"] + " " + (step.get("answer") or step.get("explain", "")))
        bot.flags.append({"step": step["id"], "reason": "customer asked instead of confirming",
                          "signal": "question"})
        advance = False
    elif (ans := contrary(step, a.transcript)) and not lx.phrases_in(a.transcript, lx.RISK_PHRASES):
        # A plain no (or yes where no is right) needs no tone to understand. Same rule as the text agent.
        return _on_contrary(s, bot, step, ans)[0]
    if advance and step.get("expect") == "open" and bare_yes(a.transcript):
        parts.append(step.get("explain", ""))  # 'haan' is not an answer to 'in your own words...'
        advance = False
    if {"confirm_understanding"} & acts:
        ag = a.signals.get("agreement")
        if ag and ag.label in ("reluctant", "confused"):
            parts.append(L["unclear"] + " " + step.get("explain", ""))
            bot.flags.append({"step": step["id"], "reason": "unclear yes", "signal": ag.label})
        else:  # a low, drained answer: check in before writing it down
            parts.append(L["check"] + " " + step.get("explain", ""))
            bot.flags.append({"step": step["id"], "reason": "answer sounded drained, checked again", "signal": "flat"})
        advance = False
    elif "slow_down" in acts and "simplify" in acts and advance:
        parts.append(L["slow"] + " " + step.get("explain", ""))
        advance = False
    if "ask_privately" in acts:
        parts.append(L["private"])
        bot.flags.append({"step": step["id"], "reason": "possible coaching",
                          "signal": "second_voice/scripted"})
        advance = False
    if "pause_sensitive_action" in acts and lx.phrases_in(a.transcript, lx.RISK_PHRASES):
        parts.append(step.get("explain", "") or L["risk"])
        bot.flags.append({"step": step["id"], "reason": "risk words: " +
                          ", ".join(lx.phrases_in(a.transcript, lx.RISK_PHRASES))})
        advance = False
    if not advance and bot.stuck(step["id"]):
        bot.flags.append({"step": step["id"], "reason": "no clear answer after repeated tries"})
        acts.add("handoff_human")
    if arc_info.get("escalating") or "handoff_human" in acts:
        if arc_info.get("escalating"):
            bot.flags.append({"step": step["id"], "reason": "strain rising across the call, handed to a person"})
        bot.done = True
        bot.outcome = "paused"
        parts.append(L["handoff"])
        return " ".join(parts)

    if advance:
        bot.confirmed.append(step["id"])
        bot.confirmed_on.append({"step": step["id"], "turn": len(s.turns), "words": a.transcript})
        bot.step += 1
        parts.append(L["thanks"])
    nxt = s.step(bot)
    if nxt is None:
        bot.done = True
        bot.outcome = "paused" if blocked(bot) else "issued"
        parts.append(L["lehja_paused"] if blocked(bot) else L["lehja_done"])
    elif advance or not any(p.endswith("?") for p in parts):
        parts.append(nxt["ask"] if advance else reask(step))
    return " ".join(p for p in parts if p).strip()


def take_turn(s: Session, a: Analysis, reflex: Reflex, audio: bytes) -> dict:
    s.frustration.append(frustration(a))
    arc_info = arc(s.frustration)
    decision = reflex.decide(a, arc_info).to_dict()
    text_reply = _text_bot_turn(s, a.transcript)
    lehja_reply = _lehja_bot_turn(s, a, decision, arc_info)
    turn = {
        "n": len(s.turns),
        "transcript": a.transcript,
        "lml": to_lml(a, s.speaker_id),
        "analysis": a.to_dict(),
        "decision": decision,
        "arc": arc_info,
        "text_bot": {"reply": text_reply, "outcome": s.text_bot.outcome},
        "lehja_bot": {"reply": lehja_reply, "outcome": s.lehja_bot.outcome},
    }
    s.turns.append(turn)
    s.audio.append(audio)
    return turn


def is_calm(a: Analysis) -> bool:
    """Only calm turns teach the session baseline what 'normal' is."""
    return (a.quality == "ok" and a.get("heated") < 0.5 and a.get("hesitation") < 0.5
            and a.get("second_voice") < 0.5)


CAVEATS = {
    "question": "{she} was asking, not confirming",
    "agreement": "{her} yes was not a clear yes",
    "second_voice": "another voice was prompting {her}",
    "scripted": "{her} answer sounded read out",
    "flat": "{she} sounded flat and drained, unlike {her} normal",
}
PRONOUNS = {"she": {"she": "she", "her": "her"}, "he": {"she": "he", "her": "his"},
            "they": {"she": "they", "her": "their"}}


def _caveats(turn: dict, pronoun: str = "she") -> list[str]:
    pr = PRONOUNS.get(pronoun, PRONOUNS["they"])
    fix = lambda k: CAVEATS[k].format(**pr).replace("prompting his", "prompting him")  # noqa: E731
    """What Lehja heard in the turn a step was recorded from."""
    sig = turn["analysis"].get("signals", {})
    out = []
    if sig.get("question", {}).get("label", "").endswith("question"):
        out.append(fix("question"))
    if sig.get("agreement", {}).get("label") in ("reluctant", "confused"):
        out.append(fix("agreement"))
    if sig.get("second_voice", {}).get("label") == "second_voice":
        out.append(fix("second_voice"))
    if sig.get("scripted", {}).get("label") == "reading":
        out.append(fix("scripted"))
    if sig.get("flat", {}).get("label") == "flat_resigned" and sig["flat"].get("p", 0) >= 0.65:
        out.append(fix("flat"))
    return out


def _records(s: Session, bot: BotState) -> list[dict]:
    pr = s.scenario.get("pronoun", "she")
    return [c | {"caveats": _caveats(s.turns[c["turn"]], pr) if c["turn"] < len(s.turns) else []}
            for c in bot.confirmed_on]


def report(s: Session) -> dict:
    """Consent Evidence Report: what each bot decided, and the proof behind it."""
    evidence = []
    for t in s.turns:
        sig = t["analysis"].get("signals", {})
        notable = {k: v for k, v in sig.items()
                   if v["p"] >= 0.55 and v["label"] not in
                   ("statement", "fluent", "normal", "calm", "consistent", "single_speaker",
                    "spontaneous", "sincere")}
        if notable or t["decision"]["fired"]:
            evidence.append({
                "turn": t["n"], "transcript": t["transcript"], "lml": t["lml"],
                "signals": notable, "policies": [f["id"] for f in t["decision"]["fired"]],
            })
    return {
        "session": s.id,
        "scenario": s.scenario["title"],
        "track": s.scenario.get("track_name"),
        "outcome_words": s.scenario.get("outcome_words"),
        "customer": s.scenario.get("customer"),
        "seller": s.scenario.get("seller"),
        "baseline": s.baseline().level,
        "text_bot": {"outcome": s.text_bot.outcome or "in_progress", "confirmed": s.text_bot.confirmed,
                     "records": _records(s, s.text_bot), "flags": s.text_bot.flags},
        "lehja_bot": {"outcome": s.lehja_bot.outcome or "in_progress", "confirmed": s.lehja_bot.confirmed,
                      "records": _records(s, s.lehja_bot), "flags": s.lehja_bot.flags},
        "frustration_arc": [round(x, 3) for x in s.frustration],
        "evidence": evidence,
    }
