"""Equations of the paper against values worked out by hand."""

import math

import numpy as np
import pytest

from hiervulex.bandits.estimators import (DiscountedReliability, SlidingWindowReliability, ThompsonReliability,
                                          squash)
from hiervulex.bandits.policies import Context, SlidingWindowUCB
from hiervulex.environment.exposure import control_coverage, exposure_score
from hiervulex.environment.outcomes import CycleNoise, Outcome, OutcomeModel, contextual_credit, decision_quality
from hiervulex.supervisor.synthesis import ActionUtility, joint_risk, risk_band, synthesise


def test_exposure_equation_3(params):
    assert exposure_score(1.0, 0.8, 0.5, 2 / 3, 0.2, params.exposure) == pytest.approx(0.35 + 0.2 + 0.1 + 0.05 + 0.01)
    assert control_coverage(["a", "x"], ["a", "b"]) == 0.5


def test_joint_risk_equation_24():
    assert joint_risk(0.9, 0.5, 0.6, 0.2) == pytest.approx(0.8)
    assert joint_risk(0.9, 0.5, 0.0, 0.0) == pytest.approx(0.7)


def test_flagged_agents_are_excluded():
    assert synthesise(0.9, 0.5, 0.1, 0.6, 0.2, True, False).joint_risk == 0.5
    only_va = synthesise(0.9, 0.5, 0.1, 0.6, 0.2, False, True)
    assert (only_va.joint_risk, only_va.regression_risk, only_va.fallback) == (0.9, 0.0, True)
    halted = synthesise(0.9, 0.5, 0.1, 0.6, 0.2, True, True)
    assert halted.halted and halted.joint_risk is None


def test_action_utility_equation_25(params):
    utility = ActionUtility(params.decision)
    assert utility(0.8, 0.5) == pytest.approx([0.8 - 0.2, 0.48 - 0.06, 0.08, 0.0])
    assert utility.best(0.8, 0.5) == "patch"
    # compensating wins only while 0.24 rho < R < 0.7 rho, and accepting never beats deferring
    assert utility.best(0.3, 0.5) == "compensate"
    assert utility.best(0.1, 0.5) == "defer"


def test_risk_bands(params):
    bands = params.decision.risk_bands
    assert [risk_band(r, bands) for r in (0.9, 0.85, 0.7, 0.4, 0.39)] == ["very_high", "very_high", "high", "medium", "low"]


def test_composite_reward_equation_27(params):
    model = OutcomeModel(params)
    assert model.reward(Outcome(1, 0, 1.0, 1), 0.8) == pytest.approx(0.35 * 0.8 + 0.35 + 0.15)
    assert model.reward(Outcome(0, 1, 0.6, 0), 0.8) == pytest.approx(0.35 * 0.8 * 0.6 - 0.15)
    assert contextual_credit(Outcome(1, 0, 0.6, 1), params.reward) == pytest.approx((0.35 * 0.6 + 0.15) / 0.5)


def test_exploitation_equation_33(params):
    model = OutcomeModel(params)
    assert model.base_exploitation(True, 0.1, 0.5) == pytest.approx(0.425)
    assert model.base_exploitation(False, 0.4, 0.5) == pytest.approx(0.05)


def test_expected_reward_matches_simulation(params):
    model, rng = OutcomeModel(params), np.random.default_rng(0)
    pair = dict(kev=True, epss=0.4, exposure=0.7, pi_sw=0.2, r_hat=0.8, crit=0.5, rho=0.2)
    noise = model.noise(40_000, rng)
    for action, expected in enumerate(model.expected_rewards(**pair)):
        simulated = np.mean([model.reward(model.realise(action, n, **pair), pair["r_hat"]) for n in noise])
        assert simulated == pytest.approx(expected, abs=0.01)


def test_analyst_rules(params):
    model = OutcomeModel(params)
    actions = params.decision.actions
    accept = lambda name, r, c: model.acceptance(actions.index(name), r, c, 0.1)
    assert accept("patch", 0.5, 0.8) == 1.0 and accept("patch", 0.3, 0.8) == 0.0
    assert accept("defer", 0.7, 0.8) == accept("accept", 0.7, 0.8) == 0.0
    assert accept("compensate", 0.7, 0.3) == pytest.approx(0.85 - 0.035)


def test_decision_quality_equation_36():
    assert decision_quality([0.5, 0.5], [0.2, 0.4], [0.7, 0.9]) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        decision_quality([0.5], [0.5], [0.5])


def test_thompson_confidence_equation_16(params):
    estimator = ThompsonReliability(params.bandits, np.random.default_rng(0))
    for _ in range(8):
        estimator.update("arm", 1.0)
    deviation = math.sqrt(9 * 1 / (100 * 11))
    assert estimator.confidence("arm") == pytest.approx(0.9 * (1 - deviation / 0.5))


def test_discounted_mean_equation_11(params):
    estimator = DiscountedReliability(params.bandits, np.random.default_rng(0))
    for reward in (1.0, 0.0, 1.0):
        estimator.update("arm", reward)
    g = params.bandits.discount
    total, count = 1 + g ** 2, 1 + g + g ** 2
    bonus = math.sqrt(2 * math.log(3) / (count + params.bandits.bonus_epsilon))
    assert estimator.confidence("arm") == pytest.approx(total / count * (1 - squash(bonus)))
    assert estimator.confidence("never seen") == 0.0


def test_sliding_window_forgets(params):
    estimator = SlidingWindowReliability(params.bandits, np.random.default_rng(0))
    estimator.update("old", 1.0)
    for _ in range(params.bandits.window):
        estimator.update("new", 0.5)
    assert estimator.confidence("old") == 0.0
    assert estimator.sums["new"] == pytest.approx(0.5 * params.bandits.window)


def test_sw_ucb_reduces_to_the_plain_mean_for_constant_utility(params):
    policy, rng = SlidingWindowUCB(params, np.random.default_rng(0)), np.random.default_rng(1)
    count = len(params.decision.actions)
    context = Context(np.full(count, 0.3), np.ones(count, dtype=bool), 5.0)
    history = []
    for _ in range(200):
        action, reward = policy.select(context), rng.random()
        policy.update(context, action, reward)
        history.append((action, reward))
    recent = history[-params.bandits.window:]
    means = np.array([np.mean([r for a, r in recent if a == k]) for k in range(count)])
    sizes = np.array([sum(a == k for a, _ in recent) for k in range(count)])
    index = means + np.sqrt(2 * np.log(params.bandits.window) / sizes)
    assert policy.select(context) == int(np.argmax(index))


def test_policies_respect_the_fallback_set(params):
    from hiervulex.bandits.policies import make_policy
    actions = list(params.decision.actions)
    allowed = np.array([a in params.decision.fallback_actions for a in actions])
    for name in ("sliding_window_ucb", "discounted_ucb", "thompson", "random", "static"):
        policy = make_policy(name, params, np.random.default_rng(0))
        for cvss in np.linspace(0, 10, 60):
            context = Context(np.zeros(len(actions)), allowed, float(cvss))
            chosen = policy.select(context)
            assert allowed[chosen]
            policy.update(context, chosen, 0.5)


def test_common_random_numbers(params):
    model = OutcomeModel(params)
    noise = CycleNoise(disruption=0.05, exploitation=0.3, acceptance=0.5, efficacy=0.9)
    pair = dict(kev=True, epss=0.4, exposure=0.7, pi_sw=0.2, r_hat=0.8, crit=0.5, rho=0.2)
    patched, accepted = model.realise(0, noise, **pair), model.realise(3, noise, **pair)
    assert (patched.s_p, patched.s_e, patched.s_r) == (0, 0, 1.0)
    assert (accepted.s_p, accepted.s_e, accepted.s_r) == (1, 1, 0.0)
