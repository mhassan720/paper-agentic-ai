"""Resampling and significance tests (Section 6)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .metrics import f1_score


def stratified_resamples(labels: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Bootstrap index sets that keep the class proportions, one per row.

    The same sets are used for every system, which makes the comparisons paired.
    """
    rng = np.random.default_rng(seed)
    positive, negative = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    return np.stack([np.concatenate([rng.choice(positive, len(positive)), rng.choice(negative, len(negative))])
                     for _ in range(count)])


@dataclass(frozen=True)
class PairedTest:
    p_value: float
    rank_biserial: float


def wilcoxon(first: np.ndarray, second: np.ndarray) -> PairedTest:
    """Two-sided paired Wilcoxon signed-rank test with the matched-pairs rank-biserial correlation."""
    difference = np.asarray(first, dtype=float) - np.asarray(second, dtype=float)
    kept = difference[difference != 0]
    if not len(kept):
        return PairedTest(1.0, 0.0)
    ranks = stats.rankdata(np.abs(kept))
    effect = float((ranks[kept > 0].sum() - ranks[kept < 0].sum()) / ranks.sum())
    ties = len(np.unique(np.abs(kept))) < len(kept)
    method = "exact" if not ties else stats.PermutationMethod(n_resamples=99_999, rng=np.random.default_rng(0))
    return PairedTest(float(stats.wilcoxon(kept, method=method).pvalue), effect)


def bootstrap_f1_difference(labels: np.ndarray, first: np.ndarray, second: np.ndarray, resamples: int,
                            seed: int) -> tuple[float, float, float]:
    """Mean and 95% percentile interval of the paired difference in F1 between two predictions."""
    index = stratified_resamples(labels, resamples, seed)
    difference = np.array([f1_score(labels[i], first[i]) - f1_score(labels[i], second[i]) for i in index])
    low, high = np.quantile(difference, [0.025, 0.975])
    return float(difference.mean()), float(low), float(high)


def delong(labels: np.ndarray, first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    """DeLong test for two correlated AUCs. Returns the difference and the two-sided p-value."""
    labels = np.asarray(labels).astype(bool)
    positives, negatives = int(labels.sum()), int((~labels).sum())
    by_positive, by_negative, areas = [], [], []
    for scores in (np.asarray(first, dtype=float), np.asarray(second, dtype=float)):
        overall = stats.rankdata(scores)
        within_positive, within_negative = stats.rankdata(scores[labels]), stats.rankdata(scores[~labels])
        v10 = (overall[labels] - within_positive) / negatives
        v01 = 1.0 - (overall[~labels] - within_negative) / positives
        by_positive.append(v10)
        by_negative.append(v01)
        areas.append(v10.mean())
    covariance = np.cov(by_positive) / positives + np.cov(by_negative) / negatives
    variance = covariance[0, 0] + covariance[1, 1] - 2 * covariance[0, 1]
    difference = float(areas[0] - areas[1])
    if variance <= 0:
        return difference, 1.0 if difference == 0 else 0.0
    return difference, float(2 * stats.norm.sf(abs(difference) / np.sqrt(variance)))


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the order of the input."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    result = np.empty(len(p))
    result[order] = np.minimum(adjusted, 1.0)
    return result.tolist()
