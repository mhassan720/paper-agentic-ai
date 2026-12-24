"""Experiment 1: risk assessment accuracy (Section 6.3, Tables 7 to 10, Figure 3)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..evaluation import statistics
from ..evaluation.metrics import evaluate
from ..evaluation.report import Report, mean_std
from ..pipeline.loop import Options, vulnerability_scores
from ..pipeline.protocol import Proposed, labels_of, shuffled, without_verification
from ..baselines.llm import average_pairs
from .systems import PROPOSED, Systems

METRICS = ["precision", "recall", "f1", "auc", "f0.5", "f2", "pr_auc", "recall_at_workload"]


def resampled(labels: np.ndarray, scores: dict[str, np.ndarray], thresholds: dict[str, float], cfg) -> pd.DataFrame:
    """Every metric of every system on the same stratified bootstrap resamples."""
    index = statistics.stratified_resamples(labels, cfg.params.runs, cfg.params.base_seed)
    workload = cfg.params.evaluation.recall_at_workload
    return pd.DataFrame([
        {"system": name, "run": run, **evaluate(labels[rows], values[rows], thresholds[name], workload)}
        for name, values in scores.items() for run, rows in enumerate(index)])


def f1_runs(results: pd.DataFrame, name: str, metric: str = "f1") -> np.ndarray:
    return results[results.system == name].sort_values("run")[metric].to_numpy()


def comparisons(labels, scores, thresholds, results, reference: str, cfg) -> pd.DataFrame:
    """Reference system against each other one: Wilcoxon with Holm, bootstrap interval, DeLong."""
    rows = []
    for name in scores:
        if name == reference:
            continue
        test = statistics.wilcoxon(f1_runs(results, reference), f1_runs(results, name))
        difference, low, high = statistics.bootstrap_f1_difference(
            labels, scores[reference] >= thresholds[reference], scores[name] >= thresholds[name],
            cfg.params.evaluation.bootstrap_resamples, cfg.params.base_seed)
        auc, p_auc = statistics.delong(labels, scores[reference], scores[name])
        rows.append({"system": name, "delta_f1": difference, "ci_low": low, "ci_high": high, "wilcoxon_p": test.p_value,
                     "rank_biserial": test.rank_biserial, "delta_auc": auc, "delong_p": p_auc})
    frame = pd.DataFrame(rows)
    frame.insert(5, "wilcoxon_p_holm", statistics.holm(list(frame.wilcoxon_p)))
    frame["delong_p_holm"] = statistics.holm(list(frame.delong_p))
    return frame


def ablation_scores(runtime, proposed: Proposed, cve_ids: list[str]) -> dict[str, np.ndarray]:
    """One component removed at a time; data, models and thresholds stay fixed."""
    assessed = shuffled(runtime.assessed("evaluation"), proposed.seed)
    urgency = runtime.urgency(cve_ids)

    def score(**decide) -> np.ndarray:
        decisions, _ = proposed.decide(assessed, **decide)
        return vulnerability_scores(decisions, urgency).to_numpy()

    static = proposed.warm_up(assignment={"vulnerability": "static", "contextual": "static", "supervisor": "random"})
    return {
        "Full system": score(),
        "No supervisor": vulnerability_scores(average_pairs(assessed, assessed.r_hat, assessed.exp_hat), urgency).to_numpy(),
        "No MAB learning": score(state=static),
        "No integrity check": score(options=without_verification()),
        "No confidence weighting": score(options=Options(weighted=False)),
    }


def run(runtime) -> None:
    cfg, report = runtime.cfg, Report(runtime.cfg, "experiment1")
    systems = Systems(runtime)
    proposed = systems.proposed
    records = runtime.corpus.split("evaluation")
    labels, cve_ids = labels_of(records), [r.cve_id for r in records]
    scores = {name: s.to_numpy() for name, s in systems.scores(records, "evaluation").items()}
    results = resampled(labels, scores, systems.thresholds, cfg)
    report.raw("runs", results)
    report.raw("scores", pd.DataFrame({"cve_id": cve_ids, "label": labels, **scores}))

    report.table("table8", pd.DataFrame([
        {"System": name, **{title: mean_std(f1_runs(results, name, metric)) for title, metric in
                            (("Prec.", "precision"), ("Recall", "recall"), ("F1", "f1"), ("AUC", "auc"))}}
        for name in scores]), f"Risk assessment performance on the evaluation split (mean ± std, {cfg.params.runs} runs)")
    report.table("table9", pd.DataFrame([
        {"System": name, **{title: round(float(np.mean(f1_runs(results, name, metric))), 3) for title, metric in
                            (("F0.5", "f0.5"), ("F2", "f2"), ("PR-AUC", "pr_auc"), ("Recall@10%", "recall_at_workload"))}}
        for name in scores]), "Additional metrics on the evaluation split")
    report.table("comparisons", comparisons(labels, scores, systems.thresholds, results, PROPOSED, cfg).round(6),
                 "HierVulEx against each baseline")
    report.roc("figure3", labels, scores)

    variants = ablation_scores(runtime, proposed, cve_ids)
    thresholds = dict.fromkeys(variants, proposed.threshold)
    independent = Proposed(runtime, variant="independent")
    variants["Strictly independent agents"] = independent.scores("evaluation", cve_ids).to_numpy()
    thresholds["Strictly independent agents"] = independent.threshold
    ablation = resampled(labels, variants, thresholds, cfg)
    tests = comparisons(labels, variants, thresholds, ablation, "Full system", cfg).set_index("system")
    report.raw("ablation_runs", ablation)
    report.table("table10", pd.DataFrame([
        {"Configuration": name, "F1": mean_std(f1_runs(ablation, name)), "AUC-ROC": mean_std(f1_runs(ablation, name, "auc")),
         "Delta F1 [95% CI]": "" if name == "Full system" else
         f"{tests.delta_f1[name]:.3f} [{tests.ci_low[name]:.3f}, {tests.ci_high[name]:.3f}]",
         "p (Holm)": "" if name == "Full system" else f"{tests.wilcoxon_p_holm[name]:.2g}"}
        for name in variants]), "Ablation study")

    _label_noise(runtime, systems, records, results, report)
    later = list(runtime.corpus.later.values())
    later_labels = labels_of(later)
    outside = {name: s.to_numpy() for name, s in systems.scores(later, "out_of_time").items()}
    drift = resampled(later_labels, outside, systems.thresholds, cfg)
    report.table("out_of_time", pd.DataFrame([
        {"System": name, "F1": mean_std(f1_runs(drift, name)), "F1 (corpus window)": mean_std(f1_runs(results, name))}
        for name in outside]), f"Vulnerabilities disclosed in {cfg.params.corpus.out_of_time.year}, "
                               f"{len(later)} records, {int(later_labels.sum())} exploited")
    report.table("parsing", pd.DataFrame(runtime.factory.statistics.rates()).T.reset_index(names="agent").round(4),
                 "Failure modes of the completions")


def _label_noise(runtime, systems: Systems, records: list, results: pd.DataFrame, report: Report) -> None:
    """Alternative labelling conventions, applied to the evaluation negatives (Section 6.2.1)."""
    positives = [r for r in records if r.kev]
    rows = {name: {"System": name, "Default": float(np.mean(f1_runs(results, name)))} for name in systems.thresholds}
    environment = runtime.environment
    for title, key in (("Uncertain as negative", "uncertain_as_negative"), ("20 negatives per positive", "widened_ratio")):
        chosen = sorted(positives + [runtime.corpus.records[c] for c in runtime.corpus.alternatives[key]],
                        key=lambda r: r.cve_id)
        cve_ids = [r.cve_id for r in chosen]
        pairs = environment.split("evaluation", "alternative")
        pairs = pairs[pairs.cve_id.isin(cve_ids)].drop_duplicates("pair_id").reset_index(drop=True)
        scores = systems.baseline_scores(chosen, pairs)
        assessed = shuffled(runtime.assessor().assess(pairs), systems.proposed.seed)
        decisions, _ = systems.proposed.decide(assessed)
        scores[PROPOSED] = vulnerability_scores(decisions, runtime.urgency(cve_ids))
        outcome = resampled(labels_of(chosen), {n: s.to_numpy() for n, s in scores.items()}, systems.thresholds, runtime.cfg)
        for name in rows:
            rows[name][title] = float(np.mean(f1_runs(outcome, name)))
            rows[name][f"Change ({title.lower()})"] = rows[name][title] - rows[name]["Default"]
    report.table("label_noise", pd.DataFrame(rows.values()).round(3), "F1 under alternative labelling conventions")
