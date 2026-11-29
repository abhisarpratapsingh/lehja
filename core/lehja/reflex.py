"""Reflex: turn signals into safe agent behaviour.

Policies are plain YAML so a bank, insurer or helpline can tune them without
code. The First Law is enforced in code, not left to policy authors.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import yaml

from .detectors import Analysis

DEFAULT_POLICY_PATH = os.path.join(os.path.dirname(__file__), "policies.yaml")


class FirstLawViolation(ValueError):
    pass


@dataclass
class Decision:
    actions: list[str] = field(default_factory=list)
    fired: list[dict] = field(default_factory=list)
    say: list[str] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"actions": self.actions, "fired": self.fired, "say": self.say,
                "rejected": self.rejected}


def _check(cond, value) -> bool:
    if isinstance(cond, bool):
        return bool(value) == cond
    if isinstance(cond, list):
        return value in cond
    if isinstance(cond, str) and cond.startswith(">="):
        return value is not None and float(value) >= float(cond[2:])
    if isinstance(cond, str) and cond.startswith("<="):
        return value is not None and float(value) <= float(cond[2:])
    return value == cond


class Reflex:
    def __init__(self, path: str = DEFAULT_POLICY_PATH) -> None:
        with open(path, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        self.allowed = set(cfg["allowed_actions"])
        self.forbidden = set(cfg.get("forbidden_actions", []))
        self.policies = cfg["policies"]
        for p in self.policies:  # fail fast on a bad policy file
            bad = [a for a in p["do"] if a not in self.allowed]
            if bad:
                raise FirstLawViolation(f"policy {p['id']} uses actions outside the First Law: {bad}")

    @staticmethod
    def _values(a: Analysis, arc: dict | None) -> dict:
        v = {name: s.p for name, s in a.signals.items()}
        if "agreement" in a.signals:
            v["agreement_label"] = a.signals["agreement"].label
        if "question" in a.signals and not a.signals["question"].label.endswith("question"):
            v["question"] = min(v["question"], 0.49)
        v["escalating"] = bool(arc and arc.get("escalating"))
        return v

    def _match(self, when: dict, v: dict) -> bool:
        for key, cond in when.items():
            if key == "any":
                if not any(_check(c, v.get(k)) for k, c in cond.items()):
                    return False
            elif not _check(cond, v.get(key)):
                return False
        return True

    def decide(self, a: Analysis, arc: dict | None = None, extra: list[str] | None = None) -> Decision:
        d = Decision()
        if a.quality == "too_short":
            return d
        v = self._values(a, arc)
        for p in self.policies:
            if self._match(p["when"], v):
                d.fired.append({"id": p["id"], "actions": p["do"]})
                if p.get("say"):
                    d.say.append(p["say"])
                for act in p["do"]:
                    if act not in d.actions:
                        d.actions.append(act)
        for act in extra or []:  # e.g. an agent trying to add its own action
            self.enforce(act, d)
        return d

    def enforce(self, action: str, d: Decision) -> None:
        if action in self.forbidden or action not in self.allowed:
            d.rejected.append(action)
            return
        if action not in d.actions:
            d.actions.append(action)
