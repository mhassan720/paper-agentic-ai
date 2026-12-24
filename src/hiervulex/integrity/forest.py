"""Isolation Forest verification of agent outputs (Equations 22 and 23)."""

from __future__ import annotations

from collections import deque

import numpy as np
from joblib import Parallel, delayed

_EULER = 0.5772156649015329


def normalisation(n: np.ndarray | int) -> np.ndarray:
    """c(n): mean path length of an unsuccessful search in a binary search tree of n nodes."""
    n = np.asarray(n, dtype=float)
    return np.where(n > 2, 2.0 * (np.log(np.maximum(n - 1.0, 1.0)) + _EULER) - 2.0 * (n - 1.0) / np.maximum(n, 1.0),
                    np.where(n == 2, 1.0, 0.0))


class AnomalyForest:
    """Isolation Forest [19] with scores s(o, n) = 2^(-E[h(o)] / c(n)).

    All trees are grown level by level in one pass. The verification refits the forest every
    few outputs and scores one output per cycle, where the per-call overhead of a general
    library dominates; tests/test_integrity.py checks the scores against scikit-learn.
    Nodes are stored in heap order: the children of node k are 2k + 1 and 2k + 2.
    """

    def __init__(self, history: np.ndarray, trees: int, subsample: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        history = np.asarray(history, dtype=float)
        size, fields = min(subsample, len(history)), history.shape[1]
        if size < 2:
            raise ValueError("an isolation forest needs at least two observations")
        self.depth = int(np.ceil(np.log2(size)))
        nodes = 2 ** (self.depth + 1) - 1
        self.feature = np.full((trees, nodes), -1)
        self.threshold = np.zeros((trees, nodes))
        self.length = np.zeros((trees, nodes))
        self.expected = float(normalisation(size))
        self.rows = np.arange(trees)

        sample = np.argsort(rng.random((trees, len(history))), axis=1)[:, :size]
        values = history[sample].reshape(-1, fields)               # one row per tree and observation
        tree = np.repeat(self.rows, size)
        node = np.zeros(len(values), dtype=int)
        for level in range(self.depth + 1):
            order = np.lexsort((node, tree))
            values, tree, node = values[order], tree[order], node[order]
            starts = np.flatnonzero(np.r_[True, (np.diff(tree) != 0) | (np.diff(node) != 0)])
            counts = np.diff(np.r_[starts, len(values)])
            at = tree[starts], node[starts]
            self.length[at] = level + normalisation(counts)        # kept if the node stays a leaf
            if level == self.depth:
                break
            low, high = np.minimum.reduceat(values, starts), np.maximum.reduceat(values, starts)
            divisible = high > low
            split = divisible.any(axis=1)
            chosen = np.argmax(np.where(divisible, rng.random(divisible.shape), -1.0), axis=1)
            line = np.arange(len(starts))
            cut = rng.uniform(low[line, chosen], np.where(split, high[line, chosen], low[line, chosen]))
            self.feature[at] = np.where(split, chosen, -1)
            self.threshold[at] = cut
            group = np.repeat(line, counts)
            keep = split[group]
            values, tree, node, group = values[keep], tree[keep], node[keep], group[keep]
            if not len(values):
                break
            above = values[np.arange(len(values)), chosen[group]] > cut[group]
            node = 2 * node + 1 + above

    def score(self, output: np.ndarray) -> float:
        node = np.zeros(len(self.rows), dtype=int)
        for _ in range(self.depth):
            feature = self.feature[self.rows, node]
            below = 2 * node + 1 + (output[feature] > self.threshold[self.rows, node])
            node = np.where(feature < 0, node, below)
        return float(2.0 ** (-self.length[self.rows, node].mean() / self.expected))


class IsolationDetector:
    """Sliding window of verified outputs of one agent, with a periodically refitted forest."""

    reads_artefacts = True

    def __init__(self, settings, seed: int) -> None:
        self.settings, self.seed = settings, seed
        self.history: deque = deque(maxlen=settings.window)
        self.forest: AnomalyForest | None = None
        self.since_fit = 0
        self.threshold: float | None = None                   # delta, set by calibration

    def warm_up(self, outputs: np.ndarray) -> None:
        self.history.extend(outputs[-self.settings.window:])
        self._fit()

    def _fit(self) -> None:
        self.seed += 1
        self.forest = AnomalyForest(np.array(self.history), self.settings.trees, self.settings.subsample,
                                    self.seed)
        self.since_fit = 0

    def score(self, output: np.ndarray, reported: float) -> float:
        return self.forest.score(output)

    def observe(self, output: np.ndarray, reported: float, flagged: bool) -> None:
        """Flagged outputs never enter the history, so an adversary cannot shift the reference."""
        if flagged:
            return
        self.history.append(output)
        self.since_fit += 1
        if self.since_fit >= self.settings.refit_every:
            self._fit()


class ThresholdDetector:
    """Baseline of Section 6.5: flags a score above a static boundary."""

    reads_artefacts = False

    def __init__(self, settings, seed: int) -> None:
        self.threshold: float | None = None

    def warm_up(self, outputs: np.ndarray) -> None:
        pass

    def score(self, output: np.ndarray, reported: float) -> float:
        return reported

    def observe(self, output: np.ndarray, reported: float, flagged: bool) -> None:
        pass


class RollingZScoreDetector:
    """Baseline of Section 6.5: more than two standard deviations from the recent rolling mean."""

    reads_artefacts = False

    def __init__(self, settings, seed: int) -> None:
        self.history: deque = deque(maxlen=settings.window)
        self.threshold = settings.z_score_limit

    def warm_up(self, outputs: np.ndarray) -> None:
        self.history.extend(outputs[-self.history.maxlen:, 0])   # the score is the first entry

    def score(self, output: np.ndarray, reported: float) -> float:
        values = np.fromiter(self.history, dtype=float)
        return abs(reported - values.mean()) / max(values.std(), 1e-9)

    def observe(self, output: np.ndarray, reported: float, flagged: bool) -> None:
        self.history.append(reported)


DETECTORS = {"isolation_forest": IsolationDetector, "threshold": ThresholdDetector,
             "z_score": RollingZScoreDetector}


def smallest_threshold(clean_scores: np.ndarray, target: float) -> float:
    """Smallest delta whose false positive rate on clean outputs stays below the target."""
    ordered = np.sort(np.asarray(clean_scores, dtype=float))
    flagged = (len(ordered) - np.searchsorted(ordered, ordered, side="right")) / len(ordered)
    return float(ordered[np.argmax(flagged < target)])


def _replay(settings, seed: int, outputs: np.ndarray, delta: float) -> np.ndarray:
    """Anomaly scores of clean outputs, processed in order with the exclusion rule in force."""
    detector = IsolationDetector(settings, seed)
    detector.warm_up(outputs[:settings.window])
    scores = np.empty(len(outputs) - settings.window)
    for index, output in enumerate(outputs[settings.window:]):
        scores[index] = detector.score(output, output[0])
        detector.observe(output, output[0], scores[index] > delta)
    return scores


def calibrate_delta(settings, seed: int, agents: list[np.ndarray], n_jobs: int, tolerance: float = 1e-3
                    ) -> tuple[float, float]:
    """Smallest delta whose false positive rate stays below the target, and that rate.

    Flagged outputs leave the window, so the reference narrows and the false positive rate
    depends on delta through the history as well. Every candidate is therefore replayed over the
    calibration outputs. The rate falls with delta, which allows a bisection.
    """
    target = settings.target_false_positive_rate

    def scores(delta: float) -> np.ndarray:
        return np.concatenate(Parallel(n_jobs=min(n_jobs, len(agents)))(
            delayed(_replay)(settings, seed, outputs, delta) for outputs in agents))

    unfiltered = scores(np.inf)
    low, high = smallest_threshold(unfiltered, target), float(unfiltered.max())
    rate = float((scores(low) > low).mean())
    if rate < target:
        return low, rate
    rate = 0.0
    while high - low > tolerance:
        middle = 0.5 * (low + high)
        found = float((scores(middle) > middle).mean())
        if found < target:
            high, rate = middle, found
        else:
            low = middle
    return high, rate
