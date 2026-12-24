"""The decision loop: Phase 3 (assessment and decision) and Phase 4 (feedback).

Agent outputs are read from an assessed pair table, so the loop itself runs no language
model. This is what allows the bandit, integrity and reward analyses to replay the same
outputs (Section 6.4.4).
"""

from __future__ import annotations

import copy
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from ..bandits.estimators import RELIABILITY
from ..bandits.policies import Context, make_policy
from ..data.features import VA_FIELDS, criticality_bucket, encode_contextual
from ..environment.outcomes import CycleNoise, Outcome, OutcomeModel, contextual_credit
from ..explain import lime
from ..explain.counterfactual import CounterfactualSearch
from ..explain.surrogate import Surrogate, exact_shapley
from ..integrity.forest import DETECTORS, calibrate_delta, smallest_threshold
from ..supervisor.synthesis import ActionUtility, synthesise

TREE_FIELDS = ["r_hat", "exp_hat", "rho_hat", "c_va", "c_ca", "joint_risk", "crit"]


@dataclass
class Stream:
    """One row per decision cycle.

    `truth` drives the outcome model, `observed` is what the agents saw and returned, and
    `reference` holds the clean assessments used to score decisions. The three differ only
    when intelligence is manipulated. `package_source[i]` is the row whose package the
    supervisor receives in cycle i, which is i itself unless a package is spoofed.
    """

    truth: pd.DataFrame
    observed: pd.DataFrame
    reference: pd.DataFrame
    package_source: np.ndarray | None = None

    @classmethod
    def clean(cls, assessed: pd.DataFrame) -> "Stream":
        assessed = assessed.reset_index(drop=True)
        return cls(assessed, assessed, assessed)

    def __len__(self) -> int:
        return len(self.truth)


@dataclass
class Options:
    """Switches of the ablations (Section 6.3.2) and of the integrity conditions (Section 6.5)."""

    detector: str | None = "isolation_forest"
    weighted: bool = True


@dataclass
class Pending:
    """What a decision needs to remember until its outcome is known."""

    va_arm: tuple
    ca_arm: tuple
    context: Context | None          # None after a halt: the policy did not choose
    action: int
    r_hat: float
    tree_row: list[float]


@dataclass
class State:
    """Everything the framework carries from one cycle to the next."""

    reliability_va: object
    reliability_ca: object
    policy: object
    surrogate_va: Surrogate
    surrogate_ca: Surrogate
    window_va: deque
    window_ca: deque
    detectors: dict[str, dict[str, object]] = field(default_factory=dict)   # name -> agent -> detector
    deferred: Counter = field(default_factory=Counter)
    since_retrain: int = 0
    policy_tree: DecisionTreeClassifier | None = None
    tree_history: list = field(default_factory=list)
    pending: dict[str, Pending] = field(default_factory=dict)   # operation only, by pair

    def clone(self) -> "State":
        # fitted surrogates are never modified in place, so they can be shared
        shared = {id(self.surrogate_va): self.surrogate_va, id(self.surrogate_ca): self.surrogate_ca}
        return copy.deepcopy(self, shared)


class Framework:
    """HierVulEx without the language models: verification, synthesis, action and learning."""

    def __init__(self, cfg, environment, params=None) -> None:
        # only what the loop needs, because the framework is sent to worker processes
        self.encoder, self.topology = environment.encoder, environment.topology
        self.families = list(cfg.taxonomy.control_families)
        self.zone_index = {name: i for i, name in enumerate(environment.zones)}
        self.configure(params or cfg.params)

    def configure(self, params) -> None:
        self.params = p = params
        self.outcomes, self.utility = OutcomeModel(p), ActionUtility(p.decision)
        self.actions = list(p.decision.actions)
        self.everything = np.ones(len(self.actions), dtype=bool)
        self.fallback = np.array([a in p.decision.fallback_actions for a in self.actions])
        self.patch, self.defer = self.actions.index("patch"), self.actions.index("defer")
        self.recency_cap = int(round(p.environment.patch_history_months * 365.25 / 12))

    # -- state ----------------------------------------------------------------------------
    def new_policies(self, state: State, rng: np.random.Generator, assignment: dict | None = None) -> State:
        """Fresh bandit policies; surrogates and detectors are kept."""
        chosen = assignment or self.params.bandits.assignment
        state.reliability_va = RELIABILITY[chosen["vulnerability"]](self.params.bandits, rng)
        state.reliability_ca = RELIABILITY[chosen["contextual"]](self.params.bandits, rng)
        state.policy = make_policy(chosen["supervisor"], self.params, rng)
        state.deferred = Counter()
        return state

    def features(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return (self.encoder.encode(frame),
                encode_contextual(frame, frame.r_hat.to_numpy(), self.recency_cap))

    def initial_state(self, assessed: pd.DataFrame, rng: np.random.Generator) -> State:
        """Surrogates fitted on the most recent W completed assessments, new policies."""
        e = self.params.explain
        recent = assessed.tail(e.reference_window)
        va, ca = self.features(recent)
        state = State(None, None, None, Surrogate(e.surrogate).fit(va, recent.r_hat.to_numpy()),
                      Surrogate(e.surrogate).fit(ca, recent.exp_hat.to_numpy()),
                      deque(zip(va, recent.r_hat), maxlen=e.reference_window),
                      deque(zip(ca, recent.exp_hat), maxlen=e.reference_window))
        return self.new_policies(state, rng)

    def calibrate(self, assessed: pd.DataFrame, rng: np.random.Generator) -> tuple[State, dict[str, float]]:
        """Thresholds of the detectors on clean outputs of the calibration split (Section 6.2.4).

        The pass is causal, as in operation: the reference functions start from the first
        outputs and are refitted on the ones already processed, and every output is scored
        against the window that precedes it. Residuals and windows computed in sample would be
        too small and give a delta that flags too often. delta is shared by both agents.

        Returns the state before the pass, with calibrated detectors, and the thresholds.
        """
        settings, stream = self.params.integrity, Stream.clean(assessed)
        size, target = settings.window, settings.target_false_positive_rate
        if len(assessed) <= size:
            raise ValueError(f"calibration needs more than {size} assessed pairs, got {len(assessed)}")
        state = self.initial_state(assessed.head(size), rng)
        vectors = self.run(state.clone(), stream, rng, Options(detector=None), keep_vectors=True)[1]
        seed = int(rng.integers(2 ** 31))
        delta, rate = calibrate_delta(settings, seed, list(vectors.values()), self.params.n_jobs)
        report = {"delta": delta, "calibration_false_positive_rate": rate}
        for name, factory in DETECTORS.items():
            state.detectors[name] = {}
            for agent, outputs in vectors.items():
                detector = state.detectors[name][agent] = factory(settings, seed)
                detector.warm_up(outputs[:size])
                if name == "isolation_forest":
                    detector.threshold = delta
                elif name == "threshold":
                    detector.threshold = smallest_threshold(outputs[:, 0], target)
                    report[f"static_boundary_{agent}"] = detector.threshold
        return state, report

    # -- loop -----------------------------------------------------------------------------
    def run(self, state: State, stream: Stream, rng: np.random.Generator, options: Options = Options(),
            noise: list[CycleNoise] | None = None, keep_vectors: bool = False, simulate: bool = True
            ) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
        """Process the stream in order and return one decision record per cycle.

        With `simulate`, the outcome model answers every decision and Phase 4 follows at once.
        Without it the decisions stay in `state.pending` until :meth:`learn` receives the
        outcomes that were observed.
        """
        size = len(stream)
        noise = noise or self.outcomes.noise(size, rng)
        seen, truth, reference = stream.observed, stream.truth, stream.reference
        source = stream.package_source if stream.package_source is not None else np.arange(size)
        va_input, ca_input = self.features(seen)
        va_package = va_input[source]
        r_hat = seen.r_hat.to_numpy()[source]
        exp_hat, rho_hat = seen.exp_hat.to_numpy(), seen.rho_hat.to_numpy()
        attention = seen[[c for c in seen.columns if c.startswith("att_")]].to_numpy()
        quartile = [self.encoder.epss_quartile(e) for e in seen.epss]
        va_arms = list(zip(seen.cwe, quartile))
        buckets = self.params.criticality_buckets
        ca_arms = [(z, criticality_bucket(c, buckets)) for z, c in zip(seen.zone, seen.crit)]
        detectors = state.detectors.get(options.detector) if options.detector else None
        if options.detector and not detectors:
            raise RuntimeError(f"detector '{options.detector}' has not been calibrated")
        # the explanation artefacts take most of the time of a cycle; skipped if nothing reads them
        explain = keep_vectors or any(d.reads_artefacts for d in (detectors or {}).values())
        search = None
        if explain:
            search = CounterfactualSearch(
                seen.to_dict("records"), ca_input, self.topology,
                self.families, self.params.explain, self.params.decision.risk_bands.medium)
        columns = {name: truth[column].to_numpy() for name, column in (
            ("kev", "kev"), ("epss", "epss"), ("exposure", "exp_gt"), ("pi_sw", "pi_sw"), ("crit", "crit"))}
        seen_crit = seen.crit.to_numpy()
        clean = {"r_hat": reference.r_hat.to_numpy(), "rho": reference.rho_hat.to_numpy()}
        cvss, pair_ids = seen.cvss.to_numpy(), seen.pair_id.to_numpy()
        contradiction_va = seen.contradiction_va.to_numpy()
        contradiction_ca = seen.contradiction_ca.to_numpy()
        zones = np.eye(len(self.zone_index))[[self.zone_index[z] for z in seen.zone]]
        states = np.column_stack([r_hat, exp_hat, rho_hat, seen.crit, zones])

        rows, kept_va, kept_ca = [], [], []
        interval = self.params.explain.retrain_every
        start = 0
        while start < size:
            stop = min(size, start + interval - state.since_retrain)
            block = np.arange(start, stop)
            artefacts = self._artefacts(state, va_input[block], va_package[block], r_hat[block], ca_input[block],
                                        exp_hat[block], search, block, rng) if explain else None
            for offset, i in enumerate(block):
                c_va = state.reliability_va.confidence(va_arms[i])
                c_ca = state.reliability_ca.confidence(ca_arms[i])
                flag_va, flag_ca = bool(contradiction_va[i]) and bool(detectors), bool(contradiction_ca[i]) and bool(detectors)
                score_va = score_ca = float("nan")
                o_va = o_ca = None
                if artefacts is not None:
                    o_va = np.concatenate([[r_hat[i]], artefacts["shap"][offset], artefacts["lime"][offset],
                                           [c_va, artefacts["residual_va"][offset]]])
                    o_ca = np.concatenate([[exp_hat[i], rho_hat[i]], attention[i],
                                           [artefacts["counterfactual_exposure"][offset], c_ca,
                                            artefacts["residual_ca"][offset]]])
                    if keep_vectors:
                        kept_va.append(o_va)
                        kept_ca.append(o_ca)
                if detectors:
                    va, ca = detectors["VA"], detectors["CA"]
                    score_va, score_ca = va.score(o_va, r_hat[i]), ca.score(o_ca, exp_hat[i])
                    flag_va |= score_va > va.threshold
                    flag_ca |= score_ca > ca.threshold
                    va.observe(o_va, r_hat[i], flag_va)
                    ca.observe(o_ca, exp_hat[i], flag_ca)

                synthesis = synthesise(r_hat[i], exp_hat[i], rho_hat[i], c_va, c_ca, flag_va, flag_ca,
                                       options.weighted)
                forced = False
                if synthesis.halted:
                    # monitored until a human decides; the policy learns nothing from the cycle
                    action, utilities, context = self.defer, np.full(len(self.actions), np.nan), None
                else:
                    utilities = self.utility(synthesis.joint_risk, synthesis.regression_risk)
                    context = Context(utilities, self.fallback if synthesis.fallback else self.everything,
                                      float(cvss[i]), states[i])
                    forced = state.deferred[pair_ids[i]] >= self.params.decision.escalation_window
                    action = self.patch if forced else state.policy.select(context)
                if action == self.defer:
                    state.deferred[pair_ids[i]] += 1
                else:
                    state.deferred.pop(pair_ids[i], None)

                pending = Pending(va_arms[i], ca_arms[i], context, action, float(r_hat[i]),
                                  [r_hat[i], exp_hat[i], rho_hat[i], c_va, c_ca, synthesis.joint_risk, seen_crit[i]])
                if simulate:
                    outcome = self.outcomes.realise(
                        action, noise[i], **{name: values[i] for name, values in columns.items()},
                        r_hat=clean["r_hat"][i], rho=clean["rho"][i])
                    learned = self.learn(state, pending, outcome)
                    achieved = self.outcomes.reward(outcome, clean["r_hat"][i])
                    observed = outcome.s_p, outcome.s_e, outcome.s_r, outcome.s_d, learned, achieved
                else:
                    state.pending[pair_ids[i]] = pending
                    observed = (np.nan,) * 6
                found = artefacts["counterfactual"][offset] if artefacts else None
                rows.append((pair_ids[i], r_hat[i], exp_hat[i], rho_hat[i], c_va, c_ca, score_va, score_ca,
                             flag_va, flag_ca, synthesis.fallback, synthesis.halted, synthesis.joint_risk,
                             self.actions[action], float(utilities[action]), forced, *observed,
                             found.summary() if found else "no single change lowers exposure enough"))
            state.window_va.extend(zip(va_input[block], r_hat[block]))
            state.window_ca.extend(zip(ca_input[block], exp_hat[block]))
            state.since_retrain += len(block)
            if state.since_retrain >= interval:
                self._retrain(state, explain)
            start = stop

        decisions = pd.DataFrame(rows, columns=[
            "pair_id", "r_hat", "exp_hat", "rho_hat", "c_va", "c_ca", "score_va", "score_ca", "flag_va",
            "flag_ca", "fallback", "halted", "joint_risk", "action", "utility", "forced", "s_p", "s_e", "s_r",
            "s_d", "learned_reward", "reward", "counterfactual"])
        decisions.insert(0, "cve_id", truth.cve_id.to_numpy())
        return decisions, {"VA": np.array(kept_va), "CA": np.array(kept_ca)}

    def learn(self, state: State, pending: Pending, outcome: Outcome) -> float:
        """Phase 4: composite reward and the agent-specific credit signals (Section 5.4)."""
        reward = self.outcomes.reward(outcome, pending.r_hat)
        state.reliability_va.update(pending.va_arm, 1.0 - abs(pending.r_hat - outcome.s_e))
        state.reliability_ca.update(pending.ca_arm, contextual_credit(outcome, self.outcomes.weights))
        if pending.context is not None:
            state.policy.update(pending.context, pending.action, reward)
            state.tree_history.append((pending.tree_row, pending.action))
        return reward

    def _artefacts(self, state: State, va_input, va_package, r_hat, ca_input, exp_hat, search, rows,
                   rng) -> dict[str, np.ndarray]:
        """Explanation artefacts of one block, computed outside the agents (Section 3.7).

        The residuals compare a package with the reference function evaluated on the input that
        the package claims to assess, which exposes packages that belong to another record.
        """
        reference = state.surrogate_va.reference
        shap, _ = exact_shapley(state.surrogate_va, va_package, reference)
        found = search.solve(rows, state.surrogate_ca)
        own = state.surrogate_ca(ca_input)
        return {
            "shap": shap,
            "lime": lime.explain(state.surrogate_va, va_package, reference, self.params.explain.lime, rng),
            "residual_va": r_hat - state.surrogate_va(va_input),
            "residual_ca": exp_hat - own,
            "counterfactual_exposure": np.array([o if c is None else c.predicted for o, c in zip(own, found)]),
            "counterfactual": found,
        }

    def _retrain(self, state: State, artefacts: bool) -> None:
        """Every T_retrain cycles: the reference functions and the policy surrogate tree."""
        state.since_retrain = 0
        if artefacts:
            for window, name in ((state.window_va, "surrogate_va"), (state.window_ca, "surrogate_ca")):
                features, scores = zip(*window)
                setattr(state, name, Surrogate(self.params.explain.surrogate).fit(np.array(features), np.array(scores)))
        if state.tree_history:
            features, actions = zip(*state.tree_history)
            settings = self.params.explain.policy_tree
            state.policy_tree = DecisionTreeClassifier(
                max_depth=settings.max_depth, min_samples_leaf=settings.min_samples_leaf,
                random_state=0).fit(np.array(features), np.array(actions))

    # -- references of the evaluation -----------------------------------------------------
    def reference_rewards(self, stream: Stream, noise: list[CycleNoise], rng: np.random.Generator
                          ) -> pd.DataFrame:
        """Oracle and random policies on the same cycles and the same random draws."""
        rows = []
        truth, reference = stream.truth, stream.reference
        choices = rng.integers(0, len(self.actions), len(stream))
        for i, (kev, epss, exposure, pi_sw, crit, r_hat, rho) in enumerate(zip(
                truth.kev, truth.epss, truth.exp_gt, truth.pi_sw, truth.crit, reference.r_hat, reference.rho_hat)):
            pair = dict(kev=kev, epss=epss, exposure=exposure, pi_sw=pi_sw, r_hat=r_hat, crit=crit, rho=rho)
            oracle = self.outcomes.oracle(**pair)
            best = self.outcomes.reward(self.outcomes.realise(oracle, noise[i], **pair), r_hat)
            chance = self.outcomes.reward(self.outcomes.realise(int(choices[i]), noise[i], **pair), r_hat)
            rows.append((self.actions[oracle], best, chance))
        return pd.DataFrame(rows, columns=["oracle_action", "oracle_reward", "random_reward"])


def vulnerability_scores(decisions: pd.DataFrame, urgency: pd.Series) -> pd.Series:
    """Score per vulnerability: the maximum joint risk over its pairs (Section 6.2.3).

    `urgency` holds r-hat of every vulnerability to be scored. One without an affected asset
    has no contextual assessment and keeps r-hat, which is Equation (24) for c_CA = 0. One whose
    pairs were all halted is escalated to a human and ranked first.
    """
    grouped = decisions.assign(joint_risk=decisions.joint_risk.astype(float)).groupby("cve_id").joint_risk
    paired = grouped.max().where(grouped.count() > 0, 1.0)
    return paired.reindex(urgency.index).fillna(urgency)
