"""Post-action outcome model and the oracle that knows it (Equations 27 and 29 to 37)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CycleNoise:
    """The random draws of one decision cycle.

    Every policy compared on a cycle sees the same draws, so that a difference in reward
    comes from the action and not from the noise.
    """

    disruption: float
    exploitation: float
    acceptance: float
    efficacy: float


@dataclass(frozen=True)
class Outcome:
    s_p: int      # applied without disruption
    s_e: int      # exploited during the remediation window
    s_r: float    # proportional reduction of the exposure score
    s_d: int      # recommendation accepted without override


class OutcomeModel:
    def __init__(self, params) -> None:
        model, decision = params.outcome_model, params.decision
        self.actions = list(decision.actions)
        self.removed = np.array([decision.risk_removed[a] for a in self.actions])
        self.disruption = np.array([{"patch": 1.0, "compensate": model.compensate_disruption_factor}
                                    .get(a, 0.0) for a in self.actions])
        self.exploit_kev, self.exploit_other = model.exploit_kev, model.exploit_other
        self.efficacy = tuple(model.prevention_efficacy)
        self.analyst = model.analyst
        self.weights = params.reward

    def noise(self, cycles: int, rng: np.random.Generator) -> list[CycleNoise]:
        draws = rng.random((cycles, 3))
        efficacy = rng.uniform(*self.efficacy, cycles)
        return [CycleNoise(*row, e) for row, e in zip(draws, efficacy)]

    # -- probabilities ----------------------------------------------------------------
    def base_exploitation(self, kev: bool, epss: float, exposure: float) -> float:
        """Equation (33)."""
        return (self.exploit_kev if kev else self.exploit_other * epss) * exposure

    def acceptance(self, action: int, r_hat: float, crit: float, rho: float) -> float:
        """Probability of s_d = 1 under the three clauses of f_analyst."""
        a, name = self.analyst, self.actions[action]
        if crit > a.high_criticality:
            if name == "patch":
                return float(r_hat > a.patch_min_urgency)
            if name in ("defer", "accept") and r_hat > a.permissive_max_urgency:
                return 0.0
        return a.base_acceptance - a.regression_slope * rho

    # -- one cycle --------------------------------------------------------------------
    def realise(self, action: int, noise: CycleNoise, *, kev: bool, epss: float, exposure: float,
                pi_sw: float, r_hat: float, crit: float, rho: float) -> Outcome:
        """Equations (29) to (32) and (34)."""
        exploit = self.base_exploitation(kev, epss, exposure) * (1 - noise.efficacy * self.removed[action])
        return Outcome(
            s_p=int(noise.disruption >= self.disruption[action] * pi_sw),
            s_e=int(noise.exploitation < exploit),
            s_r=float(self.removed[action]),
            s_d=int(noise.acceptance < self.acceptance(action, r_hat, crit, rho)))

    def reward(self, outcome: Outcome, r_hat: float) -> float:
        """Composite reward R_t of Equation (27)."""
        w = self.weights
        return (w.exposure * r_hat * outcome.s_r + w.exploitation * (1 - outcome.s_e)
                + w.acceptance * outcome.s_d - w.disruption * (1 - outcome.s_p))

    def expected_rewards(self, *, kev: bool, epss: float, exposure: float, pi_sw: float,
                         r_hat: float, crit: float, rho: float) -> np.ndarray:
        """E[R_t | a, v, a_i] for every action, in closed form."""
        w = self.weights
        exploit = (self.base_exploitation(kev, epss, exposure)
                   * (1 - float(np.mean(self.efficacy)) * self.removed))
        accept = np.array([self.acceptance(a, r_hat, crit, rho) for a in range(len(self.actions))])
        return (w.exposure * r_hat * self.removed + w.exploitation * (1 - exploit)
                + w.acceptance * accept - w.disruption * self.disruption * pi_sw)

    def oracle(self, **pair) -> int:
        """Oracle-optimal action of Equation (35)."""
        return int(np.argmax(self.expected_rewards(**pair)))


def contextual_credit(outcome: Outcome, weights) -> float:
    """R_t^CA of Equation (28)."""
    return (weights.exposure * outcome.s_r + weights.disruption * outcome.s_p) / (
        weights.exposure + weights.disruption)


def decision_quality(achieved: np.ndarray, random: np.ndarray, oracle: np.ndarray) -> float:
    """Equation (36)."""
    low, high = float(np.mean(random)), float(np.mean(oracle))
    if high <= low:
        raise ValueError("the oracle policy does not improve on the random policy in this window")
    return (float(np.mean(achieved)) - low) / (high - low)
