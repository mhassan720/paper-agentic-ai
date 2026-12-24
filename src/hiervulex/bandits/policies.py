"""Action policies of the supervisory tier (Section 5.3.3) and their comparators.

The action utility U(a | R_joint, rho) of Equation (25) supplies the signal of each arm for
the pair at hand, and the composite reward R_t is what the policy learns from. Both are
combined by centring the utility on the utilities observed together with the rewards:

    mu_k(t) = mean_window(R | k) + U_k(t) - mean_window(U_k | k)

For a constant utility this is exactly the mean of Equation (12); otherwise the estimate is
corrected for how far the current pair departs from the pairs on which the arm was observed.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Context:
    """What a policy may use to select the action of one cycle."""

    utilities: np.ndarray
    admissible: np.ndarray          # boolean, by action
    cvss: float
    state: np.ndarray | None = None  # input of the reinforcement learning comparator


def _best(index: np.ndarray, context: Context) -> int:
    return int(np.argmax(np.where(context.admissible, index, -np.inf)))


class SlidingWindowUCB:
    """Equations (12), (13) and (26)."""

    def __init__(self, params, rng: np.random.Generator) -> None:
        self.window = params.bandits.window
        self.scale = params.bandits.exploration_coefficient
        count = len(params.decision.actions)
        self.entries: deque = deque()
        self.reward, self.utility, self.count = np.zeros(count), np.zeros(count), np.zeros(count)

    def select(self, context: Context) -> int:
        untried = (self.count == 0) & context.admissible
        if untried.any():
            return _best(np.where(untried, context.utilities, -np.inf), context)
        n = np.maximum(self.count, 1)
        mean = (self.reward - self.utility) / n + context.utilities
        return _best(mean + self.scale * np.sqrt(2.0 * math.log(self.window) / n), context)

    def update(self, context: Context, action: int, reward: float) -> None:
        utility = float(context.utilities[action])
        self.entries.append((action, reward, utility))
        self.reward[action] += reward
        self.utility[action] += utility
        self.count[action] += 1
        if len(self.entries) > self.window:
            old, value, signal = self.entries.popleft()
            self.reward[old] -= value
            self.utility[old] -= signal
            self.count[old] -= 1


class DiscountedUCB:
    """Equations (10) and (11)."""

    def __init__(self, params, rng: np.random.Generator) -> None:
        self.discount = params.bandits.discount
        self.scale = params.bandits.exploration_coefficient
        self.epsilon = params.bandits.bonus_epsilon
        count = len(params.decision.actions)
        self.time = 0
        self.reward, self.utility, self.count = np.zeros(count), np.zeros(count), np.zeros(count)
        self.tried = np.zeros(count, dtype=bool)

    def select(self, context: Context) -> int:
        untried = ~self.tried & context.admissible
        if untried.any():
            return _best(np.where(untried, context.utilities, -np.inf), context)
        n = np.maximum(self.count, self.epsilon)
        mean = (self.reward - self.utility) / n + context.utilities
        return _best(mean + self.scale * np.sqrt(2.0 * math.log(max(self.time, 1)) / n), context)

    def update(self, context: Context, action: int, reward: float) -> None:
        self.time += 1
        for table in (self.reward, self.utility, self.count):
            table *= self.discount
        self.reward[action] += reward
        self.utility[action] += float(context.utilities[action])
        self.count[action] += 1.0
        self.tried[action] = True


class ThompsonSampling:
    """Equations (8) and (9), on the composite reward mapped from its range to [0, 1]."""

    def __init__(self, params, rng: np.random.Generator) -> None:
        self.rng = rng
        self.low = -params.reward.disruption
        self.span = sum(params.reward.values())
        count = len(params.decision.actions)
        self.alpha = np.full(count, params.bandits.beta_prior[0])
        self.beta = np.full(count, params.bandits.beta_prior[1])
        self.utility, self.count = np.zeros(count), np.zeros(count)

    def select(self, context: Context) -> int:
        sample = self.rng.beta(self.alpha, self.beta) * self.span + self.low
        centre = np.divide(self.utility, self.count, out=context.utilities.copy(), where=self.count > 0)
        return _best(sample + context.utilities - centre, context)

    def update(self, context: Context, action: int, reward: float) -> None:
        success = min(max((reward - self.low) / self.span, 0.0), 1.0)
        self.alpha[action] += success
        self.beta[action] += 1.0 - success
        self.utility[action] += float(context.utilities[action])
        self.count[action] += 1


class RandomPolicy:
    """Uniform choice: the lower reference of Equation (36) and the no-learning ablation."""

    def __init__(self, params, rng: np.random.Generator) -> None:
        self.rng = rng

    def select(self, context: Context) -> int:
        return int(self.rng.choice(np.flatnonzero(context.admissible)))

    def update(self, context: Context, action: int, reward: float) -> None:
        pass


class StaticPolicy:
    """Fixed mapping from CVSS severity to action, without feedback."""

    def __init__(self, params, rng: np.random.Generator | None = None) -> None:
        actions = list(params.decision.actions)
        self.rules = sorted(((r.min_cvss, actions.index(r.action)) for r in params.baselines.static_cvss_action),
                            reverse=True)

    def action(self, cvss: float) -> int:
        return next(action for minimum, action in self.rules if cvss >= minimum)

    def select(self, context: Context) -> int:
        chosen = self.action(context.cvss)
        return chosen if context.admissible[chosen] else _best(context.utilities, context)

    def update(self, context: Context, action: int, reward: float) -> None:
        pass


def make_policy(name: str, params, rng: np.random.Generator):
    if name == "dqn":
        from ..baselines.dqn import DQNPolicy
        return DQNPolicy(params, rng)
    policies = {"sliding_window_ucb": SlidingWindowUCB, "discounted_ucb": DiscountedUCB,
                "thompson": ThompsonSampling, "static": StaticPolicy, "random": RandomPolicy}
    if name not in policies:
        raise ValueError(f"unknown action policy '{name}'")
    return policies[name](params, rng)
