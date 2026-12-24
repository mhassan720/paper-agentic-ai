"""Structured reasoning traces and their check against the post hoc attribution (Section 3.7)."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

# label shown in the prompt -> (placeholder, fields of the numeric encoding)
VA_LABELS = {"CVSS": ("cvss", ["cvss"]), "EPSS": ("e", ["epss"]), "PoC Available": ("p", ["poc"]),
             "CWE": ("cwe", ["cwe"]), "ATT&CK": ("t", ["technique"]), "Affected SW": ("S_aff", ["affected"])}
CA_LABELS = {"Risk Score": ("r_hat", ["r_hat"]), "Zone": ("zone", ["reach"]),
             "Adjacencies": ("adj_zones", ["n_adjacent"]), "Reachable": ("ext_reachable", ["ext_reachable"]),
             "Criticality": ("crit", ["crit"]), "Installed SW": ("sw_vers", ["sw_match"]),
             "Controls": ("ctrl", ["ctrl_cov"]), "Patch Hist.": ("H_patch", ["disruption_rate", "patch_recency"])}


def reference_trace(values: Mapping[str, str], contributions: np.ndarray, fields: Sequence[str],
                    labels: dict, count: int) -> list[dict[str, str]]:
    """Trace of the training completions: the fields that move the target most, with direction."""
    position = {name: i for i, name in enumerate(fields)}
    totals = {label: sum(contributions[position[f]] for f in names if f in position)
              for label, (_, names) in labels.items() if labels[label][0] in values}
    ranked = sorted(totals, key=lambda label: (-abs(totals[label]), label))[:count]
    return [{"field": label, "value": values[labels[label][0]],
             "effect": "raises" if totals[label] >= 0 else "lowers"} for label in ranked]


def cited(trace: Sequence[Mapping[str, str]], labels: dict) -> list[str]:
    """Labels named by a generated trace, without repetitions or unknown fields."""
    known = {label.lower().rstrip("."): label for label in labels}
    found = [known.get(str(entry.get("field", "")).strip().lower().rstrip(".")) for entry in trace]
    return list(dict.fromkeys(f for f in found if f))


def overlap(trace: Sequence[Mapping[str, str]], attribution: np.ndarray, fields: Sequence[str],
            labels: dict, count: int) -> int:
    """Number of cited fields among the `count` fields of largest absolute SHAP value."""
    top = {fields[i] for i in np.argsort(-np.abs(attribution), kind="stable")[:count]}
    return sum(bool(top & set(labels[label][1])) for label in cited(trace, labels)[:count])
