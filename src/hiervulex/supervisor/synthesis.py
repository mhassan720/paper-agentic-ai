"""Deterministic synthesis of the supervisory tier (Equations 24 and 25).

Nothing in this module involves a language model: the reported risk values are computed
from the validated outputs of the task agents.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Synthesis:
    joint_risk: float | None          # None when automated action is halted
    regression_risk: float
    fallback: bool
    halted: bool


def joint_risk(r_hat: float, exp_hat: float, c_va: float, c_ca: float) -> float:
    """Equation (24). Without any reliability evidence both agents weigh the same."""
    total = c_va + c_ca
    return 0.5 * (r_hat + exp_hat) if total <= 0 else (c_va * r_hat + c_ca * exp_hat) / total


def synthesise(r_hat: float, exp_hat: float, rho_hat: float, c_va: float, c_ca: float,
               flag_va: bool, flag_ca: bool, weighted: bool = True) -> Synthesis:
    """Joint risk with the exclusion, fallback and escalation rules of Section 5.3.2.

    A flagged agent is excluded entirely. This includes the regression risk of the
    Contextual Awareness Agent, so the fallback then weighs risk reduction alone.
    """
    if flag_va and flag_ca:
        return Synthesis(None, 0.0, True, True)
    if flag_va:
        return Synthesis(exp_hat, rho_hat, True, False)
    if flag_ca:
        return Synthesis(r_hat, 0.0, True, False)
    risk = joint_risk(r_hat, exp_hat, c_va, c_ca) if weighted else 0.5 * (r_hat + exp_hat)
    return Synthesis(risk, rho_hat, False, False)


class ActionUtility:
    """U(a | R_joint, rho) = omega_r eta(a) R_joint - omega_c kappa(a, rho), Equation (25)."""

    def __init__(self, decision) -> None:
        self.actions = list(decision.actions)
        self.removed = np.array([decision.risk_removed[a] for a in self.actions])
        self.disruption = np.array([decision.disruption_factor[a] for a in self.actions])
        self.risk_weight, self.cost_weight = decision.risk_weight, decision.cost_weight

    def __call__(self, risk: float, rho: float) -> np.ndarray:
        return self.risk_weight * self.removed * risk - self.cost_weight * self.disruption * rho

    def best(self, risk: float, rho: float) -> str:
        return self.actions[int(np.argmax(self(risk, rho)))]


def risk_band(risk: float, bands: dict[str, float]) -> str:
    """Risk level shown to analysts (Table 20)."""
    for name, minimum in sorted(bands.items(), key=lambda item: -item[1]):
        if risk >= minimum:
            return name
    return "low"
