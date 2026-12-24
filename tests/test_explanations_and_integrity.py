import itertools
import math

import numpy as np
import pytest
from sklearn.ensemble import IsolationForest

from hiervulex.explain import lime, trace
from hiervulex.explain.surrogate import exact_shapley
from hiervulex.integrity.forest import (AnomalyForest, IsolationDetector, RollingZScoreDetector, calibrate_delta,
                                        smallest_threshold)


def nonlinear(x):
    return x[:, 0] * x[:, 1] + np.maximum(x[:, 2], 0.3) - 0.5 * x[:, 3] ** 2


def test_shapley_values_match_the_definition():
    rng = np.random.default_rng(0)
    reference, instance = rng.random((50, 4)), rng.random(4)
    baseline = reference.mean(axis=0)

    def value(subset):
        x = baseline.copy()
        x[list(subset)] = instance[list(subset)]
        return nonlinear(x[None])[0]

    expected = [sum(math.factorial(len(s)) * math.factorial(3 - len(s)) / 24 * (value((*s, i)) - value(s))
                    for size in range(4) for s in itertools.combinations([j for j in range(4) if j != i], size))
                for i in range(4)]
    values, empty = exact_shapley(nonlinear, instance, reference)
    assert values[0] == pytest.approx(expected)
    assert values[0].sum() == pytest.approx(nonlinear(instance[None])[0] - empty)      # efficiency


def test_lime_recovers_the_sign_and_sparsity(params):
    rng = np.random.default_rng(0)
    reference = rng.random((500, 8))
    weights = np.array([2.0, -1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
    found = lime.explain(lambda x: x @ weights, np.ones((1, 8)), reference, params.explain.lime, rng)[0]
    assert np.count_nonzero(found) == params.explain.lime.nonzero
    assert found[0] > found[2] > 0 > found[1]


def test_trace_overlap():
    fields = ["cvss", "epss", "poc", "cwe", "technique", "affected"]
    written = [{"field": "EPSS", "value": "0.9", "effect": "raises"}, {"field": "ATT&CK", "value": "T1190", "effect": "raises"},
               {"field": "Invented", "value": "1", "effect": "raises"}]
    assert trace.cited(written, trace.VA_LABELS) == ["EPSS", "ATT&CK"]
    assert trace.overlap(written, np.array([0.1, 0.5, 0.3, 0.2, 0.0, 0.0]), fields, trace.VA_LABELS, 3) == 1


def test_forest_agrees_with_scikit_learn(params):
    rng, s = np.random.default_rng(0), params.integrity
    window, points = rng.normal(size=(s.window, 6)), rng.normal(size=(200, 6)) * 2
    own = AnomalyForest(window, s.trees, s.subsample, 1)
    first, second = (-IsolationForest(n_estimators=s.trees, max_samples=s.subsample, random_state=seed)
                     .fit(window).score_samples(points) for seed in (1, 2))
    ours = np.array([own.score(p) for p in points])
    # as close to scikit-learn as two scikit-learn forests with different seeds are to each other
    assert np.corrcoef(ours, first)[0, 1] > np.corrcoef(first, second)[0, 1] - 0.01
    assert abs(ours.mean() - first.mean()) < 0.01


def test_threshold_keeps_the_false_positive_rate_below_the_target():
    scores = np.arange(100) / 100
    delta = smallest_threshold(scores, 0.08)
    assert (scores > delta).mean() < 0.08 <= (scores > delta - 0.01).mean()


def test_calibrated_delta_holds_under_the_exclusion_rule(params):
    import copy
    settings = copy.deepcopy(params.integrity)
    settings.trees, settings.window = 50, 256
    rng = np.random.default_rng(0)
    delta, rate = calibrate_delta(settings, 1, [rng.normal(size=(800, 4)), rng.normal(size=(800, 5))], 1)
    assert rate < settings.target_false_positive_rate
    assert 0.4 < delta < 0.8


def test_flagged_outputs_never_enter_the_reference(params):
    rng = np.random.default_rng(0)
    detector = IsolationDetector(params.integrity, 1)
    detector.warm_up(rng.normal(size=(params.integrity.window, 3)))
    before = len(detector.history), detector.history[-1].copy()
    detector.observe(np.full(3, 9.0), 0.9, flagged=True)
    assert len(detector.history) == before[0] and np.array_equal(detector.history[-1], before[1])


def test_rolling_z_score(params):
    detector = RollingZScoreDetector(params.integrity, 0)
    detector.warm_up(np.array([[0.4], [0.6]] * 50))
    assert detector.score(None, 0.8) == pytest.approx(3.0)
    assert detector.threshold == 2.0
