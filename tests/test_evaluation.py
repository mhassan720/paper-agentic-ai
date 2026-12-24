import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.metrics import f1_score as reference_f1

from hiervulex.evaluation import statistics
from hiervulex.experiments.exp5_use_case import operator_targets
from hiervulex.evaluation.metrics import best_f1_threshold, evaluate, recall_at_workload


@pytest.fixture(scope="module")
def scored():
    rng = np.random.default_rng(0)
    labels = (rng.random(600) < 0.2).astype(int)
    return labels, labels + rng.normal(0, 0.8, 600), labels + rng.normal(0, 1.4, 600)


def test_threshold_maximises_f1(scored):
    labels, scores, _ = scored
    chosen = best_f1_threshold(labels, scores)
    best = max(reference_f1(labels, scores >= t) for t in scores)
    assert evaluate(labels, scores, chosen, 0.1)["f1"] == pytest.approx(best)


def test_recall_at_workload_shares_ties():
    labels = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    assert recall_at_workload(labels, np.zeros(10), 0.1) == pytest.approx(0.1)
    assert recall_at_workload(labels, np.arange(10)[::-1], 0.1) == 0.5


def test_resamples_keep_the_prevalence(scored):
    labels = scored[0]
    index = statistics.stratified_resamples(labels, 20, 1)
    assert index.shape == (20, 600)
    assert set(labels[index].sum(axis=1)) == {labels.sum()}


def test_wilcoxon_with_twenty_clear_differences():
    test = statistics.wilcoxon(np.arange(1, 21) / 10, np.zeros(20))
    assert test.p_value == pytest.approx(2 / 2 ** 20)              # the smallest value for n = 20
    assert test.rank_biserial == 1.0


def test_holm():
    assert statistics.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_delong_against_a_bootstrap(scored):
    labels, first, second = scored
    difference, p_value = statistics.delong(labels, first, second)
    draws = [np.subtract(*(stats.rankdata(s[i])[labels[i] == 1].sum() for s in (first, second)))
             for i in statistics.stratified_resamples(labels, 2000, 2)]
    scale = labels.sum() * (labels == 0).sum()
    z = difference / (np.std(draws) / scale)
    assert difference == pytest.approx(np.mean(draws) / scale, abs=0.01)
    assert abs(stats.norm.isf(p_value / 2)) == pytest.approx(abs(z), rel=0.1)


def test_operator_targets():
    minute = pd.date_range("2024-01-01", periods=10, freq="min", tz="UTC")
    alerts = pd.Series(minute)
    table = operator_targets(alerts, minute[1], raised=minute[2], acted=minute[3], recorded=minute[5],
                             recorded_action=minute[9]).set_index("Target")
    assert table.iloc[0].tolist() == [3, 6, "50.0%"]
    assert table.iloc[1].tolist() == [120.0, 480.0, "75.0%"]
    missing = operator_targets(alerts, minute[1], pd.NaT, minute[3], minute[5], minute[1])
    assert missing.Framework.tolist() == ["not reached", 120.0]
    assert missing.Improvement.tolist() == ["undefined", "undefined"]


def test_identical_systems_do_not_differ(scored):
    labels, scores, _ = scored
    assert statistics.delong(labels, scores, scores) == (0.0, 1.0)
    assert statistics.wilcoxon(scores, scores).p_value == 1.0
