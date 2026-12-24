"""Evaluation protocol of the proposed framework: calibrate, warm up, score (Section 6.2.3)."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace

import numpy as np
import pandas as pd

from ..data.storage import read_json, read_state, source_digest, write_json, write_state
from ..evaluation.metrics import best_f1_threshold
from .loop import Framework, Options, State, Stream, vulnerability_scores


def shuffled(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    return frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def labels_of(records) -> np.ndarray:
    return np.array([int(r.kev) for r in records])


def effective_parameters(cfg):
    """Parameters of experiment.yaml, with the calibrated values if the configuration asks for them."""
    params = copy.deepcopy(cfg.params)
    source = params.calibration.source
    if source == "calibrated":
        found = read_json(cfg.work("calibration", "selection.json"), "hiervulex calibrate")
        params.bandits.discount, params.bandits.window = found["discount"], found["window"]
        params.decision.risk_weight, params.decision.cost_weight = found["risk_weight"], found["cost_weight"]
        params.reward.update(found["reward"])
    elif source != "config":
        raise ValueError("calibration.source must be 'config' or 'calibrated'")
    return params


class Proposed:
    """HierVulEx with everything it learns on the calibration split.

    `start` is the state before the calibration pass, `warm` the state after it, `fresh` the
    warm state with untrained bandit policies, and `threshold` the joint risk that maximises F1
    on the calibration split. None of them sees the evaluation split.
    """

    def __init__(self, runtime, variant: str | None = None, model: str | None = None, tuned: bool = True,
                 params=None) -> None:
        self.runtime, self.cfg = runtime, runtime.cfg
        if tuned:
            from ..training.run import require_gate
            chosen = variant or self.cfg.params.agents.variant
            require_gate(self.cfg, ("vulnerability", chosen, model), ("contextual", chosen, model))
        self.options = dict(variant=variant, model=model, tuned=tuned)
        self.params = params or effective_parameters(self.cfg)
        self.framework = Framework(self.cfg, runtime.environment, self.params)
        self.seed = self.cfg.params.base_seed
        records = runtime.corpus.split("calibration")
        self.calibration = shuffled(runtime.assessed("calibration", **self.options), self.seed)
        self.urgency = runtime.urgency([r.cve_id for r in records], **self.options)
        stored = self.cfg.work("cache", f"calibrated-{self._identity()}.pkl")
        if stored.is_file():
            self.start, self.detection, self.warm, self.threshold = read_state(stored)
            return
        rng = np.random.default_rng([self.seed, 3])
        self.start, self.detection = self.framework.calibrate(self.calibration, rng)
        self.warm = self.warm_up()
        decisions, _ = self.framework.run(self.warm.clone(), Stream.clean(self.calibration), rng)
        scores = vulnerability_scores(decisions, self.urgency)
        self.threshold = best_f1_threshold(labels_of(records), scores.to_numpy())
        write_state(stored, (self.start, self.detection, self.warm, self.threshold))

    def _identity(self) -> str:
        """Hash of everything the calibrated state depends on."""
        digest = hashlib.sha256(source_digest().encode())
        digest.update(json.dumps(self.params, sort_keys=True, default=str).encode())
        for table in (self.calibration.astype(str), self.urgency.to_frame()):
            digest.update(pd.util.hash_pandas_object(table).to_numpy().tobytes())
        return digest.hexdigest()[:24]

    def warm_up(self, framework: Framework | None = None, assignment: dict | None = None,
                options: Options = Options()) -> State:
        """One pass over the calibration split with fresh policies."""
        framework = framework or self.framework
        rng = np.random.default_rng([self.seed, 4])
        state = framework.new_policies(self.start.clone(), rng, assignment)
        framework.run(state, Stream.clean(self.calibration), rng, options)
        return state

    def __getstate__(self) -> dict:
        """Worker processes receive the learned state without the corpus, models and stores."""
        return {**self.__dict__, "runtime": None}

    @property
    def fresh(self) -> State:
        return self.framework.new_policies(self.warm.clone(), np.random.default_rng([self.seed, 6]))

    def decide(self, assessed: pd.DataFrame, state: State | None = None, framework: Framework | None = None,
               options: Options = Options(), keep_vectors: bool = False):
        """Run the online loop over assessed pairs, starting from the warm state."""
        rng = np.random.default_rng([self.seed, 5])
        return (framework or self.framework).run((state or self.warm).clone(), Stream.clean(assessed), rng, options,
                                                 keep_vectors=keep_vectors)

    def scores(self, split: str, cve_ids: list[str], **decide) -> pd.Series:
        """Joint risk of each vulnerability of a split."""
        assessed = shuffled(self.runtime.assessed(split, **self.options), self.seed)
        assessed = assessed[assessed.cve_id.isin(cve_ids)].reset_index(drop=True)
        decisions, _ = self.decide(assessed, **decide)
        return vulnerability_scores(decisions, self.runtime.urgency(cve_ids, **self.options))

    def reparameterised(self, change) -> tuple[Framework, State]:
        """Framework and warm state after `change(params)`; models, detectors and thresholds stay fixed."""
        params = copy.deepcopy(self.params)
        change(params)
        framework = copy.copy(self.framework)
        framework.configure(params)
        return framework, self.warm_up(framework)


def without_verification(options: Options = Options()) -> Options:
    return replace(options, detector=None)


def calibrate(runtime) -> dict:
    """Select gamma, tau, omega and the reward weights on the training split (Section 6.2.4).

    gamma, tau and omega are chosen by five-fold cross-validation on the training split. The
    criterion is the regret against the oracle over the held-out fold for tau, omega_r and
    omega_c, and the error of the predicted credit for gamma, whose policy does not act. The
    reward weights are chosen on the calibration split by F1.
    """
    from joblib import Parallel, delayed
    cfg = runtime.cfg
    c, seed = cfg.params.calibration, cfg.params.base_seed
    assessed = shuffled(runtime.assessed("finetune", "calibration"), seed)
    folds = np.array_split(np.random.default_rng(seed).permutation(assessed.cve_id.unique()), c.folds)
    template = Framework(cfg, runtime.environment)          # sent to the workers, not the corpus

    def configured(params) -> Framework:
        framework = copy.copy(template)
        framework.configure(params)
        return framework

    def regret(change, fold: int) -> float:
        params = copy.deepcopy(cfg.params)
        change(params)
        framework = configured(params)
        rng = np.random.default_rng([seed, fold])
        held_out = assessed[assessed.cve_id.isin(folds[fold])].head(c.cycles)
        rest = assessed[~assessed.cve_id.isin(folds[fold])].head(c.cycles)
        options = Options(detector=None)
        state = framework.initial_state(rest, rng)
        framework.run(state, Stream.clean(rest), rng, options)
        # all candidates are compared under the configured reward
        judge = configured(cfg.params)
        stream = Stream.clean(held_out)
        noise = judge.outcomes.noise(len(stream), rng)
        decisions, _ = framework.run(state, stream, rng, options, noise)
        return float((judge.reference_rewards(stream, noise, rng).oracle_reward - decisions.reward).sum())

    def credit_error(discount: float, fold: int) -> float:
        from ..bandits.estimators import DiscountedReliability
        from ..data.features import criticality_bucket
        from ..environment.outcomes import contextual_credit
        framework = configured(cfg.params)
        rng = np.random.default_rng([seed, fold])
        held_out = assessed[assessed.cve_id.isin(folds[fold])].head(c.cycles)
        decisions, _ = framework.run(framework.initial_state(held_out, rng), Stream.clean(held_out), rng,
                                     Options(detector=None))
        bandits = copy.deepcopy(cfg.params.bandits)
        bandits.discount = discount
        estimator, errors = DiscountedReliability(bandits, rng), []
        for zone, crit, outcome in zip(held_out.zone, held_out.crit, decisions.itertuples()):
            arm = zone, criticality_bucket(crit, cfg.params.criticality_buckets)
            total, count = estimator._state(arm)
            credit = contextual_credit(outcome, cfg.params.reward)
            if count > 0:
                errors.append((total / count - credit) ** 2)
            estimator.update(arm, credit)
        return float(np.mean(errors))

    def cross_validate(function, candidates) -> dict:
        jobs = [(value, fold) for value in candidates for fold in range(c.folds)]
        results = Parallel(n_jobs=cfg.params.n_jobs)(delayed(function)(*job) for job in jobs)
        return {value: float(np.mean([r for (v, _), r in zip(jobs, results) if v == value])) for value in candidates}

    def set_window(value):
        return lambda p: p.bandits.update(window=value)

    def set_weights(value):
        return lambda p: p.decision.update(risk_weight=value[0], cost_weight=value[1])

    discount = cross_validate(credit_error, list(c.discount_grid))
    window = cross_validate(lambda v, f: regret(set_window(v), f), list(c.window_grid))
    weights = cross_validate(lambda v, f: regret(set_weights(v), f),
                             [(r, w) for r in c.risk_weight_grid for w in c.cost_weight_grid])

    proposed = Proposed(runtime, params=copy.deepcopy(cfg.params))
    labels = labels_of(runtime.corpus.split("calibration"))
    from ..evaluation.metrics import evaluate
    reward = {}
    for name, values in c.reward_grid.items():
        framework, state = proposed.reparameterised(
            lambda p, v=values: p.reward.update(dict(zip(("exposure", "exploitation", "acceptance", "disruption"), v))))
        decisions, _ = proposed.decide(proposed.calibration, state, framework)
        scores = vulnerability_scores(decisions, proposed.urgency).to_numpy()
        reward[name] = evaluate(labels, scores, best_f1_threshold(labels, scores),
                                cfg.params.evaluation.recall_at_workload)["f1"]
    chosen = max(reward, key=reward.get)
    risk_weight, cost_weight = min(weights, key=weights.get)
    selection = {
        "discount": min(discount, key=discount.get), "window": min(window, key=window.get),
        "risk_weight": risk_weight, "cost_weight": cost_weight,
        "reward": dict(zip(("exposure", "exploitation", "acceptance", "disruption"), c.reward_grid[chosen])),
        "criteria": {"discount_credit_error": discount, "window_regret": window,
                     "weight_regret": {f"{r}/{w}": v for (r, w), v in weights.items()}, "reward_f1": reward},
        "detection": proposed.detection, "risk_threshold": proposed.threshold}
    write_json(cfg.work("calibration", "selection.json"), selection)
    runtime.audit.write("calibrated", **{k: v for k, v in selection.items() if k != "criteria"})
    return selection
