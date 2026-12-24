"""Experiment 6: faithfulness of explanations and analyst review (Sections 3.7 and 6.8, Tables 21 and 22)."""

from __future__ import annotations

import json
import re
from dataclasses import replace

import numpy as np
import pandas as pd

from ..agents.prompts import contextual_values, vulnerability_values
from ..data.features import CA_FIELDS, VA_FIELDS
from ..environment.poisoning import risk_inflation
from ..environment.use_case import load_triage
from ..evaluation.report import Report, mean_std
from ..explain import faithfulness, lime, trace
from ..explain.counterfactual import CounterfactualSearch
from ..explain.surrogate import exact_shapley
from ..pipeline.assessment import observed_record
from ..pipeline.deliberation import deliberate
from ..pipeline.loop import Options, Stream
from ..pipeline.protocol import Proposed, labels_of, shuffled
from .exp1_accuracy import f1_runs, resampled


def run_faithfulness(runtime) -> None:
    """Fidelity of the reference functions, deletion tests and counterfactual validity (Section 3.7)."""
    cfg, report = runtime.cfg, Report(runtime.cfg, "experiment6")
    e, token = cfg.params.explain, cfg.params.agents.mask_token
    proposed, assessor = Proposed(runtime), runtime.assessor()
    assessed = runtime.assessed("evaluation")
    state, framework, rng = proposed.warm, proposed.framework, np.random.default_rng([proposed.seed, 40])
    va, ca = framework.features(assessed)
    records = assessed.drop_duplicates("cve_id").index.to_numpy()
    report.table("fidelity", pd.DataFrame([
        {"Agent": "Vulnerability Agent", "R2": state.surrogate_va.fidelity(va[records], assessed.r_hat.to_numpy()[records])},
        {"Agent": "Contextual Awareness Agent", "R2": state.surrogate_ca.fidelity(ca, assessed.exp_hat.to_numpy())}]).round(3),
        "Fidelity of the reference functions on held-out assessments")

    values = [vulnerability_values(runtime.records[c], cfg.params.agents) for c in assessed.cve_id.iloc[records]]
    outputs = assessor.vulnerability.run(values)
    names = [faithfulness.VA_PLACEHOLDERS[f] for f in VA_FIELDS]
    reference = state.surrogate_va.reference
    attributions = {"SHAP": exact_shapley(state.surrogate_va, va[records], reference)[0],
                    "LIME": lime.explain(state.surrogate_va, va[records], reference, e.lime, rng)}
    rows = []
    for method, weights in attributions.items():
        top, random = faithfulness.deletion_test(assessor.vulnerability, values, outputs, weights, names, "risk_score",
                                                 token, e.deletion_top_k, rng)
        rows.append({"Artefact": method, "Agent": "Vulnerability Agent", "Top fields": top, "Random fields": random})
    ca_values = [contextual_values(p, p["r_hat"], cfg.params.agents) for p in assessed.to_dict("records")]
    ca_outputs = assessor.contextual.run(ca_values)
    columns = [c for c in assessed.columns if c.startswith("att_")]
    top, random = faithfulness.deletion_test(assessor.contextual, ca_values, ca_outputs, assessed[columns].to_numpy(),
                                             [c.removeprefix("att_") for c in columns], "exposure_score", token, e.deletion_top_k, rng)
    rows.append({"Artefact": "Attention", "Agent": "Contextual Awareness Agent", "Top fields": top, "Random fields": random})
    report.table("deletion", pd.DataFrame(rows).round(3), f"Mean score change when {e.deletion_top_k} fields are masked")

    search = CounterfactualSearch(assessed.to_dict("records"), ca, runtime.environment.topology,
                                  cfg.taxonomy.control_families, e, cfg.params.decision.risk_bands.medium)
    share, count = faithfulness.counterfactual_validity(assessor, assessed, search, state.surrogate_ca, cfg.params.decision.risk_bands.medium)
    report.table("counterfactuals", pd.DataFrame([{"Returned": count, "Confirmed by the agent": round(share, 3)}]),
                 "Counterfactuals re-run on the changed environment")
    if state.policy_tree is not None:
        from sklearn.tree import export_text
        from ..pipeline.loop import TREE_FIELDS
        classes = [cfg.params.decision.actions[i] for i in state.policy_tree.classes_]
        text = export_text(state.policy_tree, feature_names=TREE_FIELDS, class_names=classes)
        (report.directory / "policy_tree.txt").write_text(text, encoding="utf-8")


def _edited(output, names: list[str], spans: dict, score: str) -> str | None:
    """The trace with one cited number moved to the opposite end of its scale, cut before the score."""
    entries = json.loads(json.dumps(output.values["trace"]))
    for entry in entries:
        label = trace.cited([entry], spans)
        value = str(entry["value"])
        if not label or not re.fullmatch(r"\d+(\.\d+)?|yes|no|true|false", value.lower()):
            continue
        swap = {"yes": "no", "no": "yes", "true": "false", "false": "true"}
        if value.lower() in swap:
            entry["value"] = swap[value.lower()]
        else:
            limit = 10.0 if label[0] == "CVSS" else float(max(len(names), 1)) if label[0] == "Adjacencies" else 1.0
            digits = len(value.partition(".")[2])
            entry["value"] = f"{limit - float(value):.{digits}f}" if float(value) <= limit else "0"
        return "{" + f'"trace": {json.dumps(entries, ensure_ascii=False)}, "{score}": '
    return None


def run_traces(runtime) -> None:
    """Table 21."""
    cfg, report = runtime.cfg, Report(runtime.cfg, "experiment6")
    settings, token, top = cfg.params.explain.trace, cfg.params.agents.mask_token, cfg.params.explain.deletion_top_k
    records = runtime.corpus.split("evaluation")
    labels, cve_ids = labels_of(records), [r.cve_id for r in records]
    default, reasoning = Proposed(runtime), Proposed(runtime, variant="trace")
    f1 = resampled(labels, {"default": default.scores("evaluation", cve_ids).to_numpy(),
                            "trace": reasoning.scores("evaluation", cve_ids).to_numpy()},
                   {"default": default.threshold, "trace": reasoning.threshold}, cfg)
    pairs = runtime.environment.split("evaluation")
    plain, traced = runtime.assessed("evaluation"), runtime.assessed("evaluation", variant="trace")
    tokens = 0.5 * ((traced.tokens_va - plain.tokens_va).mean() + (traced.tokens_ca - plain.tokens_ca).mean())
    rng = np.random.default_rng([reasoning.seed, 41])
    clean = _trace_checks(runtime, reasoning, pairs, rng, settings, token, top, probes=True)
    attack = risk_inflation(pairs, cfg.params.experiments.poisoning.scenario_rate, cfg.params.experiments.poisoning, rng)
    manipulated = _trace_checks(runtime, reasoning, attack.observed, rng, settings, token, top, probes=False)
    report.table("table21", pd.DataFrame([
        {"Measure": "F1 with structured reasoning", "Value": mean_std(f1_runs(f1, "trace"))},
        {"Measure": "F1 without", "Value": mean_std(f1_runs(f1, "default"))},
        {"Measure": "Additional tokens per task agent", "Value": f"{tokens:.0f}"},
        {"Measure": "Additional decoding time (token ratio)",
         "Value": f"{(traced.tokens_va + traced.tokens_ca).sum() / (plain.tokens_va + plain.tokens_ca).sum() - 1:.0%}"},
        {"Measure": f"Cited fields among top-{settings.cited_fields} SHAP fields", "Value": f"{clean['overlap']:.2f}"},
        {"Measure": "Traces marked inconsistent (clean / poisoned)", "Value": f"{clean['inconsistent']:.0%} / {manipulated['inconsistent']:.0%}"},
        {"Measure": "Score change when masking cited / uncited fields", "Value": f"{clean['cited']:.3f} / {clean['uncited']:.3f}"},
        {"Measure": "Score changed after editing a cited value in the trace", "Value": f"{clean['edited']:.0%}"}]),
        "Structured reasoning traces of the task agents")


def _trace_checks(runtime, proposed: Proposed, frame: pd.DataFrame, rng, settings, token, top, probes: bool) -> dict[str, float]:
    """Consistency with SHAP for both agents and, with `probes`, the masking and editing tests."""
    cfg = runtime.cfg
    assessor = runtime.assessor("trace", attention=False)
    assessed = assessor.assess(frame)
    va, ca = proposed.framework.features(assessed)
    unique = assessed.drop_duplicates(["cve_id", "epss", "poc"]).index.to_numpy()
    va_values = [vulnerability_values(observed_record(runtime.records[row.cve_id], row), cfg.params.agents)
                 for row in assessed.iloc[unique].itertuples(index=False)]
    ca_values = [contextual_values(p, p["r_hat"], cfg.params.agents) for p in assessed.to_dict("records")]
    state, collected = proposed.warm, {}
    for agent, values, features, surrogate, names, labels, score in (
            (assessor.vulnerability, va_values, va[unique], state.surrogate_va, VA_FIELDS, trace.VA_LABELS, "risk_score"),
            (assessor.contextual, ca_values, ca, state.surrogate_ca, CA_FIELDS, trace.CA_LABELS, "exposure_score")):
        outputs = agent.run(values)
        shap = exact_shapley(surrogate, features, surrogate.reference)[0]
        shared = np.array([trace.overlap(o.values["trace"], s, names, labels, top) for o, s in zip(outputs, shap)])
        collected.setdefault("overlap", []).append(shared.mean())
        collected.setdefault("inconsistent", []).append(np.mean(shared < settings.min_overlap))
        if not probes:
            continue
        every = [placeholder for placeholder, _ in labels.values()]
        cited = [[labels[c][0] for c in trace.cited(o.values["trace"], labels)] for o in outputs]
        rest = [list(rng.permutation([p for p in every if p not in c])[:len(c)]) for c in cited]
        for name, fields in (("cited", cited), ("uncited", rest)):
            collected.setdefault(name, []).append(faithfulness.masked_change(agent, values, outputs, fields, score, token).mean())
        edits = [(i, _edited(o, list(runtime.environment.zones), labels, score)) for i, o in enumerate(outputs)]
        edits = [(i, text) for i, text in edits if text]
        prompts = agent.prompts([values[i] for i, _ in edits])
        answers = agent.complete([replace(p, prefix=text) for p, (_, text) in zip(prompts, edits)])
        moved = [abs(a.values[score] - outputs[i].values[score]) > settings.score_tolerance for a, (i, _) in zip(answers, edits)]
        collected.setdefault("edited", []).append(np.mean(moved))
    return {name: float(np.mean(values)) for name, values in collected.items()}


def prepare_review(runtime) -> None:
    """Builds the case pack of the analyst review (Section 6.8.2).

    Cases are stratified by agreement with the recorded triage decision and a few are replayed
    under risk inflation. Half of each stratum and half of the replayed cases are shown with
    explanations, the other half without.
    """
    cfg, report = runtime.cfg, Report(runtime.cfg, "experiment6")
    review, rng = cfg.params.experiments.review, np.random.default_rng([cfg.params.base_seed, 42])
    proposed, triage = Proposed(runtime), load_triage(cfg)
    pairs = runtime.environment.split("use_case").set_index("pair_id")
    decided = triage.assign(pair_id=triage.cve_id + "@" + triage.asset_id).drop_duplicates("pair_id")
    frame = pairs.loc[decided.pair_id].reset_index()
    clean = runtime.assessor().assess(frame)
    attack = risk_inflation(frame, review.poisoning_rate, cfg.params.experiments.poisoning, rng)
    attacked = runtime.assessor().assess(attack.observed)
    runs = {}
    for name, stream in (("clean", Stream.clean(clean)), ("poisoned", Stream(clean, attacked, clean))):
        decisions, vectors = proposed.framework.run(proposed.warm.clone(), stream, np.random.default_rng([proposed.seed, 43]),
                                                    Options(), keep_vectors=True)
        runs[name] = decisions, deliberate(runtime, stream.observed, decisions, vectors)
    agrees = runs["clean"][0].action.to_numpy() == decided.action.to_numpy()
    chosen = []
    for number, (stratum, rows) in enumerate((("agreement", np.flatnonzero(agrees)), ("disagreement", np.flatnonzero(~agrees)))):
        if len(rows) < review.cases_per_stratum:
            raise ValueError(f"only {len(rows)} cases of {stratum}, {review.cases_per_stratum} needed")
        half = review.poisoned_cases // 2
        manipulated = rng.permutation(np.intersect1d(rows, np.flatnonzero(attack.poisoned)))[:half]
        others = rng.permutation(np.setdiff1d(rows, manipulated))[:review.cases_per_stratum - len(manipulated)]
        # an odd number of replayed cases leans to one condition here and to the other in the next stratum
        shown = [(position + number) % 2 == 0 for position in range(len(manipulated))]
        chosen += [(stratum, "poisoned", int(r), explained) for r, explained in zip(manipulated, shown)]
        remaining = review.cases_per_stratum // 2 - sum(shown)
        chosen += [(stratum, "clean", int(r), position < remaining) for position, r in enumerate(others)]
    cases, key = [], []
    for number, index in enumerate(rng.permutation(len(chosen)), 1):
        stratum, version, row, explained = chosen[index]
        record = runs[version][1][row]
        shown = record if explained else {k: record[k] for k in (
            "cve_id", "asset_id", "group", "product", "status", "action_text", "joint_risk", "risk_level", "control_category", "human_review_required")}
        cases.append({"case_id": number, "recommendation": shown})
        key.append({"case_id": number, "stratum": stratum, "condition": "with" if explained else "without", "poisoned": int(version == "poisoned"),
                    "flagged": int(record["human_review_required"])})
    (report.directory / "review_cases.json").write_text(json.dumps(cases, indent=2, default=float), encoding="utf-8")
    report.table("review_key", pd.DataFrame(key), "Assignment of the review cases (not shown to the analyst)")


def analyse_review(runtime) -> None:
    """Table 22, computed from the records of the review session. Descriptive, without tests."""
    cfg, report = runtime.cfg, Report(runtime.cfg, "experiment6")
    cases = pd.read_csv(cfg.path("analyst_review.case_records"))
    items = pd.read_csv(cfg.path("analyst_review.questionnaire"))
    needed = {"case_records": ({"case_id", "condition", "poisoned", "decision", "decision_time_s", "handled_correctly"}, cases),
              "questionnaire": ({"instrument", "item", "response", "reverse"}, items)}
    for name, (columns, frame) in needed.items():
        if columns - set(frame.columns):
            raise ValueError(f"{name}: missing columns {sorted(columns - set(frame.columns))}")
    rows = {"Median decision time (s)": [], "Accepted / modified / overridden": [], "Manipulated cases handled correctly": []}
    for condition in ("without", "with"):
        part = cases[cases.condition == condition]
        counts = part.decision.value_counts()
        attacked = part[part.poisoned == 1]
        rows["Median decision time (s)"].append(f"{part.decision_time_s.median():.0f}")
        rows["Accepted / modified / overridden"].append(" / ".join(str(int(counts.get(d, 0))) for d in ("accept", "modify", "override")))
        rows["Manipulated cases handled correctly"].append(f"{int(attacked.handled_correctly.sum())} of {len(attacked)}")
    table = [{"Measure": m, "Without explanations": a, "With explanations": b} for m, (a, b) in rows.items()]
    for instrument, (title, score) in QUESTIONNAIRES.items():
        part = items[items.instrument == instrument]
        if part.empty:
            raise ValueError(f"questionnaire: no items of instrument '{instrument}'")
        table.append({"Measure": title, "Without explanations": "", "With explanations": f"{score(part):.2f}"})
    report.table("table22", pd.DataFrame(table), f"Human-in-the-Loop review of {len(cases)} recommendations")


def _mean_response(items: pd.DataFrame, top: int) -> float:
    """Mean item score, with reverse-keyed items inverted on the 1..top scale."""
    return float(np.where(items.reverse == 1, top + 1 - items.response, items.response).mean())


QUESTIONNAIRES = {
    "trust_in_automation": ("Trust in automation (1 to 7)", lambda i: _mean_response(i, 7)),
    "system_causability": ("System Causability Scale (0 to 1)", lambda i: float(i.response.sum() / (5 * len(i)))),
    "explanation_satisfaction": ("Explanation satisfaction (1 to 5)", lambda i: _mean_response(i, 5)),
}


def run(runtime, parts: tuple[str, ...] = ("faithfulness", "traces")) -> None:
    steps = {"faithfulness": run_faithfulness, "traces": run_traces, "prepare-review": prepare_review, "review": analyse_review}
    for part in parts:
        steps[part](runtime)
