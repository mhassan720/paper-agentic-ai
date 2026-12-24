"""Multi-Armed Bandit algorithms (Section 4).

Each algorithm is used in two roles. At the task tier it tracks the reliability of an agent
per arm and supplies the confidence used by the synthesis; it never selects the score. At
the supervisory tier it selects the mitigation action.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from typing import Hashable

import numpy as np

# largest standard deviation of a variable on [0, 1]
MAX_STD = 0.5


def squash(bonus: float) -> float:
    """Maps the exploration bonus u >= 0 to [0, 1).

    Clipping at one would set the confidence to zero for every arm once t is moderately
    large, because the discounted count of an arm is bounded by 1 / (1 - gamma).
    """
    return bonus / (1.0 + bonus)


class ThompsonReliability:
    """Beta posterior per arm; confidence of Equation (16)."""

    def __init__(self, bandits, rng: np.random.Generator) -> None:
        self.prior = tuple(bandits.beta_prior)
        self.counts: dict[Hashable, tuple[float, float]] = {}

    def confidence(self, arm: Hashable) -> float:
        a, b = self.counts.get(arm, self.prior)
        mean = a / (a + b)
        std = math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
        return mean * (1.0 - std / MAX_STD)

    def update(self, arm: Hashable, reward: float) -> None:
        a, b = self.counts.get(arm, self.prior)
        self.counts[arm] = a + reward, b + 1.0 - reward


class DiscountedReliability:
    """Discounted mean per arm (Equation 11); confidence of Equation (18)."""

    def __init__(self, bandits, rng: np.random.Generator) -> None:
        self.discount, self.epsilon = bandits.discount, bandits.bonus_epsilon
        self.scale = bandits.exploration_coefficient
        self.time = 0
        self.arms: dict[Hashable, tuple[float, float, int]] = {}   # sum, count, last update

    def _state(self, arm: Hashable) -> tuple[float, float]:
        if arm not in self.arms:
            return 0.0, 0.0
        total, count, last = self.arms[arm]
        decay = self.discount ** (self.time - last)
        return total * decay, count * decay

    def confidence(self, arm: Hashable) -> float:
        total, count = self._state(arm)
        if count <= 0.0:
            return 0.0
        bonus = self.scale * math.sqrt(2.0 * math.log(max(self.time, 1)) / (count + self.epsilon))
        return total / count * (1.0 - squash(bonus))

    def update(self, arm: Hashable, reward: float) -> None:
        self.time += 1
        total, count = self._state(arm)
        self.arms[arm] = total + reward, count + 1.0, self.time


class SlidingWindowReliability:
    """Mean over the last tau observations (Equation 12), with the bonus of Equation (13)."""

    def __init__(self, bandits, rng: np.random.Generator) -> None:
        self.window, self.epsilon = bandits.window, bandits.bonus_epsilon
        self.scale = bandits.exploration_coefficient
        self.entries: deque = deque()
        self.sums: Counter = Counter()
        self.sizes: Counter = Counter()

    def confidence(self, arm: Hashable) -> float:
        count = self.sizes[arm]
        if not count:
            return 0.0
        bonus = self.scale * math.sqrt(2.0 * math.log(self.window) / (count + self.epsilon))
        return self.sums[arm] / count * (1.0 - squash(bonus))

    def update(self, arm: Hashable, reward: float) -> None:
        self.entries.append((arm, reward))
        self.sums[arm] += reward
        self.sizes[arm] += 1
        if len(self.entries) > self.window:
            old, value = self.entries.popleft()
            self.sums[old] -= value
            self.sizes[old] -= 1


class StaticReliability:
    """No learning: a confidence drawn once per arm (ablation of Section 6.3.2)."""

    def __init__(self, bandits, rng: np.random.Generator) -> None:
        self.rng = rng
        self.values: dict[Hashable, float] = {}

    def confidence(self, arm: Hashable) -> float:
        return self.values.setdefault(arm, float(self.rng.random()))

    def update(self, arm: Hashable, reward: float) -> None:
        pass


RELIABILITY = {"thompson": ThompsonReliability, "discounted_ucb": DiscountedReliability,
               "sliding_window_ucb": SlidingWindowReliability, "static": StaticReliability}
