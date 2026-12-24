"""Experiment 5: use case validation and transfer (Section 6.7, Tables 19 and 20, Figure 9)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..bandits.policies import StaticPolicy
from ..config import SCENARIO
from ..environment.use_case import load_alerts, load_triage
from ..evaluation.report import Report, mean_std
from ..pipeline.loop import Stream
from ..pipeline.protocol import labels_of, shuffled
from ..supervisor.synthesis import ActionUtility, risk_band
from ..training.examples import action_labels
from .exp1_accuracy import f1_runs, resampled
from .systems import PROPOSED, Systems

ACTING = ["patch", "compensate"]             # actions that change something on the asset


def run(runtime) -> None:
    """No component is retrained, retuned or recalibrated for the use case."""
    cfg, report = runtime.cfg, Report(runtime.cfg, "experiment5")
    cfg.require(SCENARIO)
    systems = Systems(runtime)
    proposed = systems.proposed
    _transfer(runtime, systems, report)
    assessed = shuffled(runtime.assessed("use_case"), proposed.seed)
    decisions, _ = proposed.decide(assessed)
    decided = decisions.merge(assessed[["pair_id", "asset_id", "group", "cwe", "crit"]], on="pair_id")
    _priorities(cfg, decided, report)
    _agreement(runtime, systems, assessed, decided, report)
    _targets(runtime, assessed, decided, report)


def _transfer(runtime, systems: Systems, report: Report) -> None:
    """Table 19. Part of the labelled records was used for fine-tuning, so the same comparison is
    also reported on the use case pairs whose vulnerability belongs to the evaluation split."""
    cfg, corpus = runtime.cfg, runtime.corpus
    generated = corpus.split("evaluation")
    everywhere = {n: s.to_numpy() for n, s in systems.scores(generated, "evaluation").items()}
    base = resampled(labels_of(generated), everywhere, systems.thresholds, cfg)
    present = set(runtime.environment.split("use_case").cve_id)
    held_out = {r.cve_id for r in generated}
    for name, chosen, caption in (
            ("table19", sorted(present), "Transfer of accuracy to the use case (all matched records)"),
            ("table19_held_out", sorted(present & held_out), "Transfer of accuracy to the use case (evaluation split only)")):
        records = [corpus.record(c) for c in chosen]
        labels = labels_of(records)
        if not 0 < labels.sum() < len(labels):
            raise ValueError(f"{caption}: both classes are needed, found {int(labels.sum())} of {len(labels)} exploited")
        scores = {n: s.to_numpy() for n, s in systems.scores(records, "use_case").items()}
        own = resampled(labels, scores, systems.thresholds, cfg)
        report.table(name, pd.DataFrame([{
            "System": n, "Generated": mean_std(f1_runs(base, n)), "Use case": mean_std(f1_runs(own, n)),
            "Delta": round(float(f1_runs(own, n).mean() - f1_runs(base, n).mean()), 3)} for n in scores]),
            f"{caption}, {len(records)} vulnerabilities")


def _priorities(cfg, decided: pd.DataFrame, report: Report) -> None:
    """Highest-priority pair of every subsystem, by weakness class and without identifiers."""
    ranked = decided[~decided.halted].astype({"joint_risk": float}).sort_values("joint_risk", ascending=False)
    top = ranked.drop_duplicates("group")
    report.table("table20", pd.DataFrame({
        "Subsystem": top.group, "Weakness class": top.cwe, "Urgency": top.r_hat.round(2), "Exposure": top.exp_hat.round(2),
        "Joint risk": top.joint_risk.round(2), "Risk level": [risk_band(r, cfg.params.decision.risk_bands) for r in top.joint_risk],
        "Recommended action": top.action}), "Highest-priority pairs of the use case")


def _agreement(runtime, systems: Systems, assessed: pd.DataFrame, decided: pd.DataFrame, report: Report) -> None:
    cfg = runtime.cfg
    triage = load_triage(cfg)
    triage["pair_id"] = triage.cve_id + "@" + triage.asset_id
    unknown = set(triage.pair_id) - set(assessed.pair_id)
    if unknown:
        raise ValueError(f"{len(unknown)} triage decisions refer to pairs that are not in the use case, e.g. {sorted(unknown)[:3]}")
    actions, utility, static = list(cfg.params.decision.actions), ActionUtility(cfg.params.decision), StaticPolicy(cfg.params)
    flat = runtime.assessor("independent", attention=False).assess(runtime.environment.split("use_case")).set_index("pair_id")
    flat_action = {p: utility.best(0.5 * (r.r_hat + r.exp_hat), r.rho_hat) for p, r in zip(flat.index, flat.itertuples())}
    table = assessed.set_index("pair_id")
    recommended = {
        PROPOSED: triage.pair_id.map(decided.set_index("pair_id").action),
        "Flat Multi-Agent": triage.pair_id.map(flat_action),
        "Static CVSS": triage.pair_id.map(table.cvss.map(lambda s: actions[static.action(s)])),
        "Labelling rule (Section 5.2)": triage.pair_id.map(dict(zip(table.index, action_labels(cfg, table.reset_index())))),
    }
    report.table("agreement", pd.DataFrame([
        {"System": n, "Agreeing": int((v == triage.action).sum()), "Decisions": len(triage), "Agreement": f"{(v == triage.action).mean():.1%}"}
        for n, v in recommended.items()]), "Agreement with the recorded analyst decisions")
    report.bars("figure9a", actions, {
        "Analyst (recorded)": triage.action.value_counts().reindex(actions, fill_value=0).tolist(),
        **{n: recommended[n].value_counts().reindex(actions, fill_value=0).tolist() for n in (PROPOSED, "Flat Multi-Agent", "Static CVSS")}},
        f"Decisions (of {len(triage)})")
    matrix = pd.crosstab(triage.action.to_numpy(), recommended[PROPOSED].to_numpy()).reindex(index=actions, columns=actions, fill_value=0)
    matrix.index.name = "analyst"
    report.confusion("figure9b", matrix, "Recommended by HierVulEx", "Recorded analyst decision")
    differing = triage.assign(recommended=recommended[PROPOSED], crit=triage.pair_id.map(table.crit))
    differing = differing[differing.action != differing.recommended]
    report.table("disagreements", differing.groupby(["action", "recommended"]).agg(
        Decisions=("decision_id", "size"), Mean_criticality=("crit", "mean")).round(3).reset_index(), "Disagreements by type")

    outcomes = systems.proposed.framework.outcomes
    rate = np.mean([outcomes.acceptance(actions.index(a), r, c, h) for a, r, c, h in zip(
        recommended[PROPOSED], triage.pair_id.map(table.r_hat), triage.pair_id.map(table.crit), triage.pair_id.map(table.rho_hat))])
    report.table("acceptance", pd.DataFrame([{"Recorded": round(float(triage.recommendation_accepted.mean()), 3), "f_analyst": round(float(rate), 3)}]),
                 "Acceptance rate recorded in the scenario and under the simulated analyst")


def _targets(runtime, assessed: pd.DataFrame, decided: pd.DataFrame, report: Report) -> None:
    """Replays the alerts of the executed scenario against the recorded triage.

    The attacked group is the subsystem with most alerts. The framework reaches the highest
    priority band at the first alert on an asset of the group that carries a pair in that band,
    and recommends a coordinated action when the assets alerted so far include such a pair with
    an action other than monitoring or acceptance. The analyst reference is the first triage
    decision that assigns the band, and the first that acts.
    """
    cfg = runtime.cfg
    alerts, triage = load_alerts(cfg), load_triage(cfg)
    subsystem = {a.asset_id: a.group for a in runtime.environment.assets.values() if a.source == "use_case"}
    alerts["group"], triage["group"] = alerts.asset_id.map(subsystem), triage.asset_id.map(subsystem)
    target = alerts.group.mode()[0]
    bands = cfg.params.decision.risk_bands
    highest = max(bands, key=bands.get)
    urgent = decided[(decided.group == target) & (decided.joint_risk.astype(float) >= bands[highest])]
    acting = urgent[urgent.action.isin(ACTING)]
    first = alerts[alerts.group == target].timestamp.min()
    own_triage = triage[(triage.group == target) & (triage.timestamp >= first)]     # reactions to the scenario
    table = operator_targets(
        alerts.timestamp, first,
        raised=alerts[alerts.asset_id.isin(urgent.asset_id)].timestamp.min(),
        acted=alerts[alerts.asset_id.isin(acting.asset_id)].timestamp.min(),
        recorded=own_triage[own_triage.priority_band == highest].timestamp.min(),
        recorded_action=own_triage[own_triage.action.isin(ACTING)].timestamp.min())
    report.table("operator_targets", table, f"Operator performance targets, attacked group {target}")


def operator_targets(alerts: pd.Series, first, raised, acted, recorded, recorded_action) -> pd.DataFrame:
    """Alert position of the highest band and seconds from the first alert to a coordinated action."""
    def position(moment):
        return None if pd.isna(moment) else int((alerts <= moment).sum())

    def interval(moment):
        return None if pd.isna(moment) else (moment - first).total_seconds()

    rows = []
    for name, own, reference in (
            ("Earlier identification (alert position)", position(raised), position(recorded)),
            ("Interval from first alert to coordinated action (s)", interval(acted), interval(recorded_action))):
        comparable = own is not None and reference
        rows.append({"Target": name, "Framework": "not reached" if own is None else own,
                     "Recorded": "not reached" if reference is None else reference,
                     "Improvement": f"{1 - own / reference:.1%}" if comparable else "undefined"})
    return pd.DataFrame(rows)
