"""Ground-truth completions (Section 5.2) with the spans on which the losses act."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Mapping

from ..agents.prompts import Prompt, number
from ..data.features import UNMAPPED
from ..data.records import VulnerabilityRecord


@dataclass
class Completion:
    """Completion text; `numbers` and `labels` hold character spans within it."""

    text: str = "{"
    numbers: dict[str, tuple[int, int, float]] = field(default_factory=dict)
    labels: dict[str, tuple[int, int]] = field(default_factory=dict)

    def _open(self, name: str) -> None:
        self.text += ("" if self.text == "{" else ", ") + json.dumps(name) + ": "

    def add_score(self, name: str, value: float, decimals: int, supervised: bool = False) -> None:
        self._open(name)
        start, shown = len(self.text), number(min(max(value, 0.0), 1.0), decimals)
        self.text += shown
        if supervised:
            self.numbers[name] = start, len(self.text), float(value)

    def add_text(self, name: str, value: str, label: str | None = None) -> None:
        """`label` marks the part of the value that carries a class label."""
        self._open(name)
        start = len(self.text)
        self.text += json.dumps(value, ensure_ascii=False)
        if label is not None:
            offset = self.text.rindex(label)
            if offset < start:
                raise ValueError(f"label '{label}' does not occur in '{value}'")
            self.labels[name] = offset, offset + len(label)

    def add_raw(self, name: str, value: Any) -> None:
        self._open(name)
        self.text += json.dumps(value, ensure_ascii=False)

    def close(self) -> "Completion":
        self.text += "}"
        return self


@dataclass
class Example:
    prompt: Prompt
    completion: Completion
    weight: float = 1.0


def risk_target(record: VulnerabilityRecord) -> float:
    """r_i: 1.0 for confirmed exploitation, the EPSS probability otherwise (Section 5.2.1)."""
    return 1.0 if record.kev else record.epss


def vulnerability_reasoning(values: Mapping[str, str]) -> str:
    exploit = "a public exploit is indexed" if values["p"] == "yes" else "no public exploit is indexed"
    return f"EPSS {values['e']} with CVSS {values['cvss']}; {exploit}; weakness {values['cwe']} maps to {values['t']}"


def contextual_reasoning(values: Mapping[str, str], sw_match: float) -> str:
    return (f"asset {values['asset_id']} in zone {values['zone']} at criticality {values['crit']} with "
            f"control coverage {values['ctrl']}; software match strength {sw_match:g}")


def vulnerability_completion(record: VulnerabilityRecord, values: Mapping[str, str], cfg,
                             trace: list[dict] | None = None) -> Completion:
    labels, decimals = cfg.params.training.confidence_labels, cfg.params.agents.score_decimals
    confidence = labels.kev if record.kev else labels.poc if record.poc else labels.other
    completion = Completion()
    if trace is not None:
        completion.add_raw("trace", trace)
    completion.add_score("risk_score", risk_target(record), decimals, supervised=True)
    completion.add_score("confidence", confidence, decimals)
    completion.add_text("reasoning", vulnerability_reasoning(values), label=record.technique or UNMAPPED)
    return completion.close()


def contextual_confidence(pair: Mapping[str, Any], version_known: bool) -> float:
    """Mean of the completeness of the asset record and the presence of relevant controls."""
    known = [True, True, True, True, version_known, pair["patch_recency"] == pair["patch_recency"]]
    return 0.5 * sum(known) / len(known) + 0.5 * pair["ctrl_cov"]


def contextual_completion(pair: Mapping[str, Any], values: Mapping[str, str], cfg,
                          trace: list[dict] | None = None) -> Completion:
    decimals = cfg.params.agents.score_decimals
    version_known = pair["installed"] != pair["product"]
    completion = Completion()
    if trace is not None:
        completion.add_raw("trace", trace)
    completion.add_score("exposure_score", pair["exp_gt"], decimals, supervised=True)
    completion.add_score("regression_risk", pair["disruption_rate"], decimals, supervised=True)
    completion.add_score("confidence", contextual_confidence(pair, version_known), decimals)
    completion.add_text("reasoning", contextual_reasoning(values, pair["sw_match"]))
    return completion.close()


def single_completion(record: VulnerabilityRecord, pair: Mapping[str, Any], values: Mapping[str, str],
                      cfg) -> Completion:
    decimals, labels = cfg.params.agents.score_decimals, cfg.params.training.confidence_labels
    confidence = labels.kev if record.kev else labels.poc if record.poc else labels.other
    completion = Completion()
    completion.add_score("risk_score", risk_target(record), decimals, supervised=True)
    completion.add_score("exposure_score", pair["exp_gt"], decimals, supervised=True)
    completion.add_score("confidence", confidence, decimals)
    completion.add_text("reasoning", vulnerability_reasoning(values), label=record.technique or UNMAPPED)
    return completion.close()


def supervisor_completion(decision: Mapping[str, Any], action: str, control: str, technical: str,
                          plain: str, cfg) -> Completion:
    decimals = cfg.params.agents.score_decimals
    completion = Completion()
    completion.add_score("joint_risk", decision["joint_risk"], decimals)
    completion.add_raw("action_utility", round(decision["utility"], decimals))
    completion.add_text("action", action, label=action)
    completion.add_text("control_type", control, label=control)
    completion.add_text("technical_explanation", technical)
    completion.add_text("plain_explanation", plain)
    return completion.close()
