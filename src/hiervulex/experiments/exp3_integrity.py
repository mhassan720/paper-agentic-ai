"""Experiment 3: agent integrity verification (Section 6.5, Tables 16 and 17, Figures 7 and 8)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ..environment import poisoning
from ..environment.outcomes import decision_quality
from ..evaluation.report import Report, mean_std
from ..evaluation.statistics import holm, wilcoxon
from ..explain.surrogate import exact_shapley
from ..pipeline.loop import Options, Stream
from ..pipeline.protocol import Proposed

CONDITIONS = {"Isolation Forest": "isolation_forest", "Threshold baseline": "threshold", "Statistical baseline": "z_score",
              "No check": None}
SCENARIOS = {"Risk inflation": poisoning.risk_inflation, "Risk deflation": poisoning.risk_deflation,
             "Prompt-field targeting": poisoning.prompt_field_targeting, "Assessment spoofing": poisoning.assessment_spoofing,
             "Infrastructure records": poisoning.infrastructure_records, "Low-rate poisoning": poisoning.low_rate_poisoning}


def _attack(runtime, proposed: Proposed, scenario: str, frame, rate: float, seed: int) -> poisoning.Attack:
    settings, rng = runtime.cfg.params.experiments.poisoning, np.random.default_rng([seed, 20, round(1000 * rate)])
    extra = {}
    if scenario == "Prompt-field targeting":
        surrogate = proposed.warm.surrogate_va
        extra = {"influence": np.abs(exact_shapley(surrogate, surrogate.reference, surrogate.reference)[0]).mean(axis=0),
                 "encoder": runtime.environment.encoder}
    elif scenario == "Infrastructure records":
        extra = {"zones": runtime.environment.topology["generated"], "families": runtime.cfg.taxonomy.control_families}
    return SCENARIOS[scenario](frame, rate, settings, rng, **extra)


def prepare(runtime, proposed: Proposed, cases: list[tuple[str, float]]) -> dict[tuple[str, float], list[Stream]]:
    """Attacked streams, one per case and seed, assessed by the agents in a single pass."""
    cfg, cycles = runtime.cfg, runtime.cfg.params.experiments.poisoning.cycles
    pairs = runtime.environment.split("evaluation")
    clean = [pairs.sample(cycles, random_state=seed, replace=len(pairs) < cycles).reset_index(drop=True) for seed in cfg.seeds()]
    attacks = {case: [_attack(runtime, proposed, case[0], f, case[1], s) for f, s in zip(clean, cfg.seeds())] for case in cases}
    assessed_clean = runtime.assess_many(clean, **proposed.options)
    assessed = iter(runtime.assess_many([a.observed for case in cases for a in attacks[case]], **proposed.options))
    streams = {}
    for case in cases:
        streams[case] = []
        for attack, truth in zip(attacks[case], assessed_clean):
            stream = Stream(truth, next(assessed), truth, attack.package_source)
            stream.poisoned, stream.agent = attack.poisoned, attack.agent
            streams[case].append(stream)
    return streams


def _measure(framework, state, stream: Stream, detector: str | None, seed: int) -> dict:
    noise = framework.outcomes.noise(len(stream), np.random.default_rng([seed, 21]))
    references = framework.reference_rewards(stream, noise, np.random.default_rng([seed, 22]))
    decisions, _ = framework.run(state.clone(), stream, np.random.default_rng([seed, 23]), Options(detector=detector), noise)
    flags = decisions["flag_va" if stream.agent == "VA" else "flag_ca"].to_numpy()
    caught = np.flatnonzero(flags & stream.poisoned)
    return {"detection": flags[stream.poisoned].mean() if stream.poisoned.any() else np.nan,
            "false_positive": flags[~stream.poisoned].mean(),
            "quality": decision_quality(decisions.reward, references.random_reward, references.oracle_reward),
            "first_flag": caught[0] if len(caught) else np.nan, "poisoned": int(stream.poisoned.sum())}


def evaluate(runtime, proposed: Proposed, streams, conditions=CONDITIONS) -> pd.DataFrame:
    jobs = [(scenario, rate, condition, seed, stream) for (scenario, rate), group in streams.items()
            for condition in conditions for seed, stream in zip(runtime.cfg.seeds(), group)]
    results = Parallel(n_jobs=runtime.cfg.params.n_jobs)(
        delayed(_measure)(proposed.framework, proposed.warm, stream, conditions[condition], seed)
        for _, _, condition, seed, stream in jobs)
    return pd.DataFrame([{"scenario": s, "rate": r, "condition": c, "seed": seed, **result}
                         for (s, r, c, seed, _), result in zip(jobs, results)])


def run(runtime) -> None:
    cfg, report = runtime.cfg, Report(runtime.cfg, "experiment3")
    settings, proposed = cfg.params.experiments.poisoning, Proposed(runtime)
    top = settings.scenario_rate
    cases = [("Risk inflation", r) for r in settings.rates] + [(s, top) for s in SCENARIOS if s != "Risk inflation"]
    if ("Risk inflation", top) not in cases:
        raise ValueError("experiments.poisoning.scenario_rate must be one of the poisoning rates")
    results = evaluate(runtime, proposed, prepare(runtime, proposed, cases))
    report.raw("runs", results)

    def values(scenario, rate, condition, column) -> np.ndarray:
        rows = results[(results.scenario == scenario) & (results.rate == rate) & (results.condition == condition)]
        return rows.sort_values("seed")[column].to_numpy()

    tests = [wilcoxon(values("Risk inflation", r, "Isolation Forest", "quality"), values("Risk inflation", r, "No check", "quality"))
             for r in settings.rates]
    report.table("table16", pd.DataFrame([{
        "Rate": f"{rate:.0%}", "Det. rate": mean_std(values("Risk inflation", rate, "Isolation Forest", "detection")),
        "FP rate": mean_std(values("Risk inflation", rate, "Isolation Forest", "false_positive")),
        "Quality (w/ check)": mean_std(values("Risk inflation", rate, "Isolation Forest", "quality")),
        "Quality (w/o check)": mean_std(values("Risk inflation", rate, "No check", "quality")),
        "p (Holm)": f"{p:.2g}", "r_rb": f"{test.rank_biserial:.2f}"}
        for rate, test, p in zip(settings.rates, tests, holm([t.p_value for t in tests]))]),
        "Integrity verification across poisoning rates")
    detectors = [c for c in CONDITIONS if CONDITIONS[c]]
    percent = 100 * np.array(settings.rates)

    def curves(names: dict[str, str], column: str):
        data = {label: [values("Risk inflation", r, c, column) for r in settings.rates] for label, c in names.items()}
        return ({k: np.array([x.mean() for x in v]) for k, v in data.items()},
                {k: np.array([x.std(ddof=1) for x in v]) for k, v in data.items()})

    mean, std = curves({d: d for d in detectors}, "detection")
    report.lines("figure7a", percent, mean, "Poisoning rate (%)", "Detection rate", errors=std)
    mean, std = curves({d: d for d in detectors}, "false_positive")
    report.lines("figure7b", percent, mean, "Poisoning rate (%)", "False positive rate", errors=std,
                 level=(cfg.params.integrity.target_false_positive_rate, "calibration target"))
    mean, std = curves({"With integrity check": "Isolation Forest", "Without integrity check": "No check"}, "quality")
    report.lines("figure8", percent, mean, "Poisoning rate (%)", "Decision quality", errors=std)

    rows = []
    for scenario in SCENARIOS:
        first = values(scenario, top, "Isolation Forest", "first_flag")
        rows.append({"Scenario": scenario, "Poisoned cycles": round(float(values(scenario, top, "Isolation Forest", "poisoned").mean()), 1),
                     "Det.": round(float(np.nanmean(values(scenario, top, "Isolation Forest", "detection"))), 3),
                     "FP": round(float(values(scenario, top, "Isolation Forest", "false_positive").mean()), 3),
                     "Quality w/": round(float(values(scenario, top, "Isolation Forest", "quality").mean()), 3),
                     "Quality w/o": round(float(values(scenario, top, "No check", "quality").mean()), 3),
                     "First detection (cycle)": mean_std(first[~np.isnan(first)], 0) if np.sum(~np.isnan(first)) > 1 else ""})
    report.table("table17", pd.DataFrame(rows), f"Detection and decision quality under attack scenarios at a rate of {top:.0%}")

    independent = Proposed(runtime, variant="independent")
    alone = evaluate(runtime, independent, prepare(runtime, independent, [("Risk inflation", top)]),
                     {"Isolation Forest": "isolation_forest"})
    report.table("independent", pd.DataFrame([
        {"Configuration": "Default", "Quality (w/ check)": mean_std(values("Risk inflation", top, "Isolation Forest", "quality"))},
        {"Configuration": "Strictly independent agents", "Quality (w/ check)": mean_std(alone.quality)}]),
        f"Decision quality with verification at {top:.0%} risk inflation")
