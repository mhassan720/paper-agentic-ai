"""Local surrogate explanations (Equation 5, Section 3.7)."""

from __future__ import annotations

import numpy as np


def gower_distance(instance: np.ndarray, neighbours: np.ndarray, spread: np.ndarray) -> np.ndarray:
    """Mean range-normalised absolute difference; identical fields contribute zero."""
    scale = np.where(spread > 0, spread, 1.0)
    return np.minimum(np.abs(neighbours - instance) / scale, 1.0).mean(axis=1)


def _ridge(design: np.ndarray, target: np.ndarray, weights: np.ndarray, penalty: float
           ) -> tuple[np.ndarray, float]:
    """Weighted ridge regression with an unpenalised intercept."""
    total = weights.sum()
    x_mean, y_mean = weights @ design / total, float(weights @ target / total)
    x, y = design - x_mean, target - y_mean
    gram = (x * weights[:, None]).T @ x + penalty * np.eye(design.shape[1])
    coefficients = np.linalg.solve(gram, (x * weights[:, None]).T @ y)
    return coefficients, y_mean - float(x_mean @ coefficients)


def explain(function, instances: np.ndarray, reference: np.ndarray, settings,
            rng: np.random.Generator) -> np.ndarray:
    """Coefficients of xi(x) for every instance, with at most `nonzero` entries different from zero.

    Neighbours keep each field of the instance or resample it from the empirical marginal
    of the reference window. The regression runs on the indicators of the kept fields, so a
    coefficient is the local effect of a field having its observed value.
    """
    instances = np.atleast_2d(instances)
    fields, size = instances.shape[1], settings.neighbours
    spread = np.ptp(reference, axis=0)
    kept = rng.random((len(instances), size, fields)) < settings.keep_probability
    kept[:, 0] = True                                       # the instance itself
    rows = rng.integers(0, len(reference), (len(instances), size, fields))
    samples = np.where(kept, instances[:, None], reference[rows, np.arange(fields)])
    responses = function(samples.reshape(-1, fields)).reshape(len(instances), size)
    result = np.zeros((len(instances), fields))
    for i, instance in enumerate(instances):
        distance = gower_distance(instance, samples[i], spread)
        weights = np.exp(-(distance ** 2) / settings.kernel_width ** 2)
        design = kept[i].astype(float)
        full, _ = _ridge(design, responses[i], weights, settings.ridge)
        selected = np.sort(np.argsort(-np.abs(full), kind="stable")[:settings.nonzero])
        result[i, selected], _ = _ridge(design[:, selected], responses[i], weights, settings.ridge)
    return result
