"""Schema validation, repair and consistency check of completions (Section 5.2)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import json_repair


@dataclass(frozen=True)
class Schema:
    """Fields of an agent's JSON object, in the order in which they are emitted."""

    scores: tuple[str, ...]                          # bounded to [0, 1]
    text: tuple[str, ...] = ()
    numbers: tuple[str, ...] = ()                    # unbounded
    choices: dict[str, tuple[str, ...]] = field(default_factory=dict)
    trace: bool = False


VULNERABILITY = Schema(("risk_score", "confidence"), ("reasoning",))
CONTEXTUAL = Schema(("exposure_score", "regression_risk", "confidence"), ("reasoning",))
SINGLE = Schema(("risk_score", "exposure_score", "confidence"), ("reasoning",))


def with_trace(schema: Schema) -> Schema:
    return Schema(schema.scores, schema.text, schema.numbers, schema.choices, True)


def supervisor_schema(actions: list[str], categories: list[str]) -> Schema:
    return Schema(("joint_risk",), ("technical_explanation", "plain_explanation"), ("action_utility",),
                  {"action": tuple(actions), "control_type": tuple(categories)})


@dataclass
class Parsed:
    values: dict[str, Any] | None
    malformed: bool = False             # strict parsing failed
    repaired: bool = False              # the tolerant parser recovered an object
    violations: list[str] = field(default_factory=list)


def _object(text: str) -> tuple[dict | None, bool]:
    """The JSON object in `text` and whether strict parsing was enough."""
    start = text.find("{")
    if start < 0:
        return None, False
    try:
        value, _ = json.JSONDecoder().raw_decode(text[start:])
        return (value, True) if isinstance(value, dict) else (None, False)
    except json.JSONDecodeError:
        value = json_repair.loads(text[start:])
        return (value, False) if isinstance(value, dict) and value else (None, False)


def _finite(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def parse(text: str, schema: Schema, default_score: float, default_confidence: float) -> Parsed:
    """Validate a completion. Scalars are clamped and missing fields imputed, both recorded."""
    content, strict = _object(text)
    if content is None:
        return Parsed(None, malformed=True)
    result = Parsed({}, malformed=not strict, repaired=not strict)
    present = False
    for name in schema.scores:
        value = _finite(content.get(name))
        if value is None:
            result.violations.append(f"{name}: missing")
            result.values[name] = default_confidence if name == "confidence" else default_score
            continue
        present = True
        if not 0.0 <= value <= 1.0:
            result.violations.append(f"{name}: out of range")
        result.values[name] = min(max(value, 0.0), 1.0)
    for name in schema.numbers:
        value = _finite(content.get(name))
        if value is None:
            result.violations.append(f"{name}: missing")
        result.values[name] = value
    for name, options in schema.choices.items():
        value = str(content.get(name, "")).strip().lower()
        present = present or value in options
        if value not in options:
            result.violations.append(f"{name}: not one of the options")
        result.values[name] = value if value in options else None
    for name in schema.text:
        value = content.get(name)
        if not isinstance(value, str) or not value.strip():
            result.violations.append(f"{name}: missing")
            value = ""
        result.values[name] = value.strip()
    if schema.trace:
        entries = content.get("trace")
        valid = isinstance(entries, list) and all(
            isinstance(e, dict) and {"field", "value", "effect"} <= set(e) for e in entries)
        if not valid:
            result.violations.append("trace: missing or malformed")
        result.values["trace"] = entries if valid else []
    return result if present else Parsed(None, malformed=True)


def low_confidence_default(schema: Schema, default_score: float, default_confidence: float) -> dict:
    values: dict[str, Any] = {n: default_confidence if n == "confidence" else default_score
                              for n in schema.scores}
    values.update({n: None for n in (*schema.numbers, *schema.choices)})
    values.update({n: "" for n in schema.text})
    if schema.trace:
        values["trace"] = []
    return values


def contradicts(score: float, reasoning: str, rule) -> bool:
    """Semantic contradiction between the reported score and the intensifiers in the reasoning."""
    text = reasoning.lower()

    def mentions(terms: list[str]) -> bool:
        return any(re.search(rf"\b{re.escape(term)}\b", text) for term in terms)

    high, low = mentions(rule.high_terms), mentions(rule.low_terms)
    if high == low:                      # no intensifier, or intensifiers that disagree
        return False
    return score < rule.high_requires_at_least if high else score > rule.low_requires_at_most


class FailureStatistics:
    """Rates of the three failure modes, reported per agent."""

    def __init__(self) -> None:
        self.counts: dict[str, Counter] = {}

    def add(self, agent: str, **events: bool) -> None:
        counter = self.counts.setdefault(agent, Counter())
        counter["completions"] += 1
        counter.update({name: int(value) for name, value in events.items()})

    def rates(self) -> dict[str, dict[str, float]]:
        return {agent: {"completions": c["completions"],
                        **{k: v / c["completions"] for k, v in c.items() if k != "completions"}}
                for agent, c in self.counts.items()}
