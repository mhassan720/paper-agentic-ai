"""Experiment 2: adaptive decision making (Section 6.4, Tables 11 to 15, Figures 4 to 6)."""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ..environment.shift import inject
from ..evaluation.metrics import best_f1_threshold
from ..evaluation.report import Report, mean_std
from ..evaluation.statistics import holm, wilcoxon
from ..pipeline.loop import Framework, Stream, vulnerability_scores
from ..pipeline.protocol import Proposed, labels_of, shuffled
from .exp1_accuracy import f1_runs, resampled
from .systems import single_agent_scores

ALGORITHMS = {"TS": "thompson", "D-UCB": "discounted_ucb", "SW-UCB": "sliding_window_ucb"}


def shifted_streams(runtime) -> list[pd.DataFrame]:
    """One assessed stream per seed, with the threat shift injected."""
    cfg, cycles = runtime.cfg, runtime.cfg.params.experiments.mab.cycles
    pairs = runtime.environment.split("evaluation")
    pool = np.array([r.epss for r in runtime.corpus.records.values()])
    frames = []
    for seed in cfg.seeds():
        rng = np.random.default_rng([seed, 10])
        frame = pairs.sample(cycles, random_state=seed, replace=len(pairs) < cycles)
        frames.append(inject(frame, pool, cfg.params.threat_shift, cfg.params.exposure, rng))
    return runtime.assess_many(frames)


def _simulate(framework: Framework, fresh, frame: pd.DataFrame, assignment: dict, seed: int) -> pd.DataFrame:
    """One policy on one realisation. Noise and references depend on the seed only."""
    stream = Stream.clean(frame)
    noise = framework.outcomes.noise(len(stream), np.random.default_rng([seed, 11]))
    references = framework.reference_rewards(stream, noise, np.random.default_rng([seed, 12]))
    rng = np.random.default_rng([seed, 13])
    state = framework.new_policies(fresh.clone(), rng, assignment)
    decisions, _ = framework.run(state, stream, rng, noise=noise)
    return pd.DataFrame({"cycle": np.arange(len(stream)), "action": decisions.action, "oracle": references.oracle_action,
                         "correct": (decisions.action == references.oracle_action).astype(float),
                         "regret": references.oracle_reward - decisions.reward})


def simulate_all(runtime, proposed: Proposed, frames: list[pd.DataFrame], assignments: dict[str, dict]) -> pd.DataFrame:
    jobs = [(name, assignment, seed, frame) for name, assignment in assignments.items()
            for seed, frame in zip(runtime.cfg.seeds(), frames)]
    fresh = proposed.fresh
    results = Parallel(n_jobs=runtime.cfg.params.n_jobs)(
        delayed(_simulate)(proposed.framework, fresh, frame, assignment, seed) for _, assignment, seed, frame in jobs)
    return pd.concat([r.assign(policy=name, seed=seed) for (name, _, seed, _), r in zip(jobs, results)], ignore_index=True)


def summarise(runs: pd.DataFrame, cfg) -> pd.DataFrame:
    """Total regret, accuracy around the shift and recovery time, one row per policy and seed."""
    mab, shift = cfg.params.experiments.mab, cfg.params.threat_shift.cycle
    rows = []
    for (policy, seed), frame in runs.groupby(["policy", "seed"], sort=False):
        correct = frame.sort_values("cycle").correct.to_numpy()
        before = correct[shift - mab.accuracy_window:shift]
        after = correct[shift:shift + mab.accuracy_window]
        rolling = np.convolve(correct, np.ones(mab.smoothing) / mab.smoothing, mode="valid")   # ends at i + smoothing - 1
        steady = rolling[shift - mab.accuracy_window:shift - mab.smoothing + 1]
        reached = np.flatnonzero(rolling[shift:] >= steady.mean() - steady.std())
        rows.append({"policy": policy, "seed": seed, "regret": frame.regret.sum(), "pre": before.mean(),
                     "post": after.mean(), "recovery": reached[0] + mab.smoothing - 1 if len(reached) else np.nan})
    return pd.DataFrame(rows)


def run(runtime, parts: tuple[str, ...] = ("policies", "sensitivity", "models", "prompts", "assignments")) -> None:
    cfg, report = runtime.cfg, Report(runtime.cfg, "experiment2")
    proposed = Proposed(runtime)
    default = dict(cfg.params.bandits.assignment)
    if "policies" in parts or "assignments" in parts:
        frames = shifted_streams(runtime)
    if "policies" in parts:
        _policies(runtime, proposed, frames, default, report)
    if "sensitivity" in parts:
        _sensitivity(runtime, proposed, report)
    if "models" in parts:
        _models(runtime, proposed, report)
    if "prompts" in parts:
        _prompts(runtime, proposed, report)
    if "assignments" in parts:
        _assignments(runtime, proposed, frames, report)


def _policies(runtime, proposed, frames, default, report) -> None:
    cfg, mab = runtime.cfg, runtime.cfg.params.experiments.mab
    runs = simulate_all(runtime, proposed, frames,
                        {name: {**default, "supervisor": policy} for name, policy in mab.policies.items()})
    summary = summarise(runs, cfg)
    report.raw("policy_runs", runs)
    by = {name: summary[summary.policy == name].sort_values("seed") for name in mab.policies}
    proposed_name = next(n for n, p in mab.policies.items() if p == default["supervisor"])
    others = [n for n in by if n != proposed_name]
    tests = {m: {n: wilcoxon(by[proposed_name][m].to_numpy(), by[n][m].to_numpy()) for n in others} for m in ("post", "regret")}
    adjusted = {m: dict(zip(others, holm([t.p_value for t in tests[m].values()]))) for m in tests}
    report.table("table11", pd.DataFrame([{
        "Policy": name, "Regret": mean_std(rows.regret, 1), "Acc. pre": mean_std(rows.pre), "Acc. post": mean_std(rows.post),
        "Recovery (cycles)": mean_std(rows.recovery.dropna(), 0) if rows.recovery.notna().sum() > 1 else "no recovery",
        "Recovered runs": int(rows.recovery.notna().sum()),
        "p post (Holm)": "" if name == proposed_name else f"{adjusted['post'][name]:.2g}",
        "r_rb post": "" if name == proposed_name else f"{tests['post'][name].rank_biserial:.2f}",
        "p regret (Holm)": "" if name == proposed_name else f"{adjusted['regret'][name]:.2g}"} for name, rows in by.items()]),
        f"Policy performance over {mab.cycles} decision cycles with a threat shift")
    curves = runs.groupby(["policy", "cycle"]).agg(correct=("correct", "mean"), regret=("regret", "mean")).reset_index()
    cycles = np.arange(mab.cycles)
    table = {n: curves[curves.policy == n].sort_values("cycle") for n in by}
    shift = (cfg.params.threat_shift.cycle, "threat shift")
    report.lines("figure4", cycles, {n: t.regret.cumsum().to_numpy() for n, t in table.items()},
                 "Decision cycle", "Cumulative regret", shift)
    report.lines("figure5", cycles, {n: t.correct.rolling(mab.smoothing, min_periods=1).mean().to_numpy() for n, t in table.items()},
                 "Decision cycle", f"Policy accuracy (rolling mean, {mab.smoothing} cycles)", shift)


def _evaluation(runtime):
    records = runtime.corpus.split("evaluation")
    return labels_of(records), [r.cve_id for r in records], shuffled(runtime.assessed("evaluation"), runtime.cfg.params.base_seed)


def _sensitivity(runtime, proposed: Proposed, report) -> None:
    """F1 and operational outcomes under changed bandit, reward and utility parameters."""
    cfg, mab = runtime.cfg, runtime.cfg.params.experiments.mab
    labels, cve_ids, assessed = _evaluation(runtime)
    urgency = runtime.urgency(cve_ids)
    profiles = list(cfg.params.environment.profiles)

    def measure(change, by_profile: bool) -> tuple[np.ndarray, pd.DataFrame]:
        framework, state = proposed.reparameterised(change)
        parts = [assessed[assessed.group == g].reset_index(drop=True) for g in profiles] if by_profile else [assessed]
        decisions = [proposed.decide(p, state, framework)[0] for p in parts]
        runs = [f1_runs(resampled(labels, {"x": vulnerability_scores(d, urgency).to_numpy()}, {"x": proposed.threshold}, cfg), "x")
                for d in decisions]
        return np.mean(runs, axis=0), pd.concat(decisions)

    def weights(values):
        names = ("exposure", "exploitation", "acceptance", "disruption")
        return lambda p: p.reward.update(dict(zip(names, np.array(values, dtype=float) / sum(values))))

    jobs = ([("tau", v, lambda p, v=v: p.bandits.update(window=v), False) for v in mab.window_values]
            + [("gamma", v, lambda p, v=v: p.bandits.update(discount=v), False) for v in mab.discount_values]
            + [("reward", n, weights(v), True) for n, v in mab.reward_weights.items()]
            + [("omega_c", v, lambda p, v=v: p.decision.update(cost_weight=v), False) for v in mab.cost_weight_values])
    outcomes = Parallel(n_jobs=cfg.params.n_jobs)(delayed(measure)(job[2], job[3]) for job in jobs)
    found = {(kind, value): result for (kind, value, *_), result in zip(jobs, outcomes)}
    panels = []
    for kind, label, values, chosen in (("tau", "SW-UCB window size τ", mab.window_values, proposed.params.bandits.window),
                                        ("gamma", "Discounted UCB factor γ", mab.discount_values, proposed.params.bandits.discount)):
        runs = [found[kind, v][0] for v in values]
        panels.append((label, values, [r.mean() for r in runs], [r.std(ddof=1) for r in runs], chosen))
    report.sensitivity("figure6", panels)
    report.table("table12", pd.DataFrame([{"Configuration": n, "Weights": str(tuple(v)), "F1": mean_std(found["reward", n][0])}
                                          for n, v in mab.reward_weights.items()]),
                 "F1 sensitivity to the composite reward weights, averaged over the five organisational profiles")
    rows = []
    for v in mab.cost_weight_values:
        f1, decisions = found["omega_c", v]
        mix = decisions.action.value_counts(normalize=True)
        rows.append({"omega_c": v, "F1": mean_std(f1), "Disruption rate": round(1 - decisions.s_p.mean(), 4),
                     **{a: round(float(mix.get(a, 0.0)), 3) for a in cfg.params.decision.actions}})
    report.table("omega_sweep", pd.DataFrame(rows), "Sensitivity to the operational cost weight")


def _models(runtime, default: Proposed, report) -> None:
    cfg = runtime.cfg
    labels, cve_ids, _ = _evaluation(runtime)
    calibration = runtime.corpus.split("calibration")
    held, held_labels = [r.cve_id for r in calibration], labels_of(calibration)
    rows = []
    for model in cfg.params.experiments.model_variation:
        proposed = default if model == cfg.params.agents.task_model else Proposed(runtime, model=model)
        single = single_agent_scores(runtime, runtime.environment.split("evaluation"), cve_ids, model)
        limit = best_f1_threshold(held_labels, single_agent_scores(
            runtime, runtime.environment.split("calibration"), held, model).to_numpy())
        results = resampled(labels, {"full": proposed.scores("evaluation", cve_ids).to_numpy(), "single": single.to_numpy()},
                            {"full": proposed.threshold, "single": limit}, cfg)
        full, alone = f1_runs(results, "full"), f1_runs(results, "single")
        rows.append({"Task-tier base model": model, "F1": mean_std(full), "Single-Agent": mean_std(alone),
                     "Delta": round(float(full.mean() - alone.mean()), 3)})
    report.table("table13", pd.DataFrame(rows), "F1 with alternative task-tier models")


def _prompts(runtime, default: Proposed, report) -> None:
    labels, cve_ids, _ = _evaluation(runtime)
    rows = []
    for title, variant, tuned in (("Original prompt, fine-tuned", "original", True), ("Revised prompt, fine-tuned", "revised", True),
                                  ("Revised few-shot prompt, not fine-tuned", "revised", False),
                                  ("Original prompt, not fine-tuned", "original", False)):
        proposed = default if (variant, tuned) == ("original", True) else Proposed(runtime, variant=variant, tuned=tuned)
        results = resampled(labels, {"x": proposed.scores("evaluation", cve_ids).to_numpy()}, {"x": proposed.threshold}, runtime.cfg)
        assessed = runtime.assessed("evaluation", variant=variant, tuned=tuned)
        rows.append({"Configuration": title, "F1": mean_std(f1_runs(results, "x")),
                     "Exposure MAE": round(float((assessed.exp_hat - assessed.exp_gt).abs().mean()), 3)})
    report.table("table14", pd.DataFrame(rows), "Effect of the prompt and of fine-tuning")


def _assignments(runtime, proposed: Proposed, frames, report) -> None:
    """All 27 assignments of the three algorithms to the three agents."""
    names = {", ".join(t): dict(zip(("vulnerability", "contextual", "supervisor"), (ALGORITHMS[n] for n in t)))
             for t in product(ALGORITHMS, repeat=3)}
    summary = summarise(simulate_all(runtime, proposed, frames, names), runtime.cfg)
    regret = {n: g.sort_values("seed").regret.to_numpy() for n, g in summary.groupby("policy")}
    chosen = next(n for n, a in names.items() if a == dict(runtime.cfg.params.bandits.assignment))
    others = [n for n in names if n != chosen]
    adjusted = dict(zip(others, holm([wilcoxon(regret[chosen], regret[n]).p_value for n in others])))
    table = pd.DataFrame([{"Assignment (VA, CA, SA)": n + (" (proposed)" if n == chosen else ""), "mean": regret[n].mean(),
                           "Regret": mean_std(regret[n], 1), "Acc. post": mean_std(summary[summary.policy == n].post),
                           "p against proposed (Holm)": "" if n == chosen else f"{adjusted[n]:.2g}"} for n in names])
    table = table.sort_values("mean").drop(columns="mean")
    table["Rank"] = np.arange(1, len(table) + 1)
    report.table("table15", table, "Assignments of bandit algorithms to the agents")
