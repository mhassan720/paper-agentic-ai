"""Reference function g_k of each task agent and exact Shapley values (Section 3.7)."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score


class Surrogate:
    """Gradient-boosted regression from an agent's structured input fields to its emitted score."""

    def __init__(self, settings) -> None:
        self.settings = settings
        self.model: HistGradientBoostingRegressor | None = None
        self.reference: np.ndarray | None = None

    def fit(self, features: np.ndarray, scores: np.ndarray) -> "Surrogate":
        self.model = HistGradientBoostingRegressor(
            learning_rate=self.settings.learning_rate, max_iter=self.settings.max_iter,
            max_leaf_nodes=self.settings.max_leaf_nodes, min_samples_leaf=self.settings.min_samples_leaf,
            early_stopping=False, random_state=0).fit(features, scores)
        self.reference = features
        return self

    def __call__(self, features: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("the surrogate has not been fitted")
        return self.model.predict(features)

    def fidelity(self, features: np.ndarray, scores: np.ndarray) -> float:
        """R^2 against the agent on held-out assessments."""
        return float(r2_score(scores, self(features)))


@lru_cache(maxsize=None)
def _shapley_operator(count: int) -> tuple[np.ndarray, np.ndarray]:
    """All 2^n coalitions, and the matrix that maps their values to Equation (4)."""
    coalitions = ((np.arange(1 << count)[:, None] >> np.arange(count)) & 1).astype(bool)
    size = coalitions.sum(axis=1)
    factorial = [math.factorial(i) for i in range(count + 1)]
    weight = np.array([factorial[s] * factorial[count - s - 1] if s < count else 0 for s in range(count + 1)],
                      dtype=float) / factorial[count]
    # a coalition S enters phi_i with +w(|S|-1) if it contains i and with -w(|S|) otherwise
    inside = np.where(size > 0, weight[np.maximum(size - 1, 0)], 0.0)
    outside = np.where(size < count, weight[size], 0.0)
    operator = np.where(coalitions, inside[:, None], -outside[:, None]).T
    return coalitions, operator


def exact_shapley(function, instances: np.ndarray, reference: np.ndarray, block: int = 256
                  ) -> tuple[np.ndarray, float]:
    """Shapley values by full enumeration of the coalitions.

    Absent features take their marginal expectation over the reference window. Returns the
    attributions (one row per instance) and the value of the empty coalition.
    """
    instances = np.atleast_2d(instances)
    count = instances.shape[1]
    coalitions, operator = _shapley_operator(count)
    baseline = reference.mean(axis=0)
    values = []
    for start in range(0, len(instances), block):
        part = instances[start:start + block]
        grid = np.where(coalitions[None], part[:, None], baseline[None, None])
        values.append(function(grid.reshape(-1, count)).reshape(len(part), -1))
    values = np.concatenate(values)
    return values @ operator.T, float(values[0, 0])
