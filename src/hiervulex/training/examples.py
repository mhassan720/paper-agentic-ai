"""Training instances of the agents, and the worked examples of the revised prompts."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ..agents.prompts import contextual_values, vulnerability_values
from ..data.corpus import Corpus
from ..data.features import CA_FIELDS, VA_FIELDS, encode_contextual, record_table
from ..environment.build import Environment
from ..explain.trace import CA_LABELS, VA_LABELS, reference_trace
from ..supervisor.record import reference_explanations, split_artefacts, supervisor_values
from ..supervisor.synthesis import ActionUtility
from .targets import (Example, contextual_completion, risk_target, single_completion, supervisor_completion,
                      vulnerability_completion)


def inverse_frequency(classes: list) -> np.ndarray:
    """Instance weights that give every class the same total weight (Section 6.2.1)."""
    values, index, counts = np.unique(np.asarray(classes).astype(str), return_inverse=True, return_counts=True)
    return (len(index) / (len(values) * counts))[index]


def vulnerability_contributions(encoder, frame: pd.DataFrame, target: np.ndarray, reference: pd.DataFrame,
                                reference_target: np.ndarray) -> np.ndarray:
    """Signed association of each field with the target, scaled by its standardised deviation."""
    base = encoder.encode(reference)
    mean, std = base.mean(axis=0), np.maximum(base.std(axis=0), 1e-9)
    centred = reference_target - reference_target.mean()
    slope = ((base - mean) / std * centred[:, None]).mean(axis=0)
    return (encoder.encode(frame) - mean) / std * slope


def exposure_contributions(features: np.ndarray, reference: np.ndarray, weights) -> np.ndarray:
    """Contributions of Equation (3), which is linear in its fields."""
    coefficient = {"sw_match": weights.software_match, "reach": weights.reachability,
                   "crit": weights.criticality, "ctrl_cov": -weights.control_gap}
    return (features - reference.mean(axis=0)) * np.array([coefficient.get(f, 0.0) for f in CA_FIELDS])


def vulnerability_examples(cfg, agent, corpus: Corpus, environment: Environment, split: str) -> list[Example]:
    records = corpus.split(split)
    traces = [None] * len(records)
    if agent.schema.trace:
        reference = corpus.split("finetune")
        contributions = vulnerability_contributions(
            environment.encoder, record_table(records), np.array([risk_target(r) for r in records]),
            record_table(reference), np.array([risk_target(r) for r in reference]))
        traces = [reference_trace(vulnerability_values(r, cfg.params.agents), c, VA_FIELDS, VA_LABELS,
                                  cfg.params.explain.trace.cited_fields) for r, c in zip(records, contributions)]
    weights = inverse_frequency([r.kev for r in records])
    examples = []
    for record, trace, weight in zip(records, traces, weights):
        values = vulnerability_values(record, cfg.params.agents)
        examples.append(Example(agent.template.render(values),
                                vulnerability_completion(record, values, cfg, trace), float(weight)))
    return examples


def contextual_examples(cfg, agent, environment: Environment, assessed: pd.DataFrame) -> list[Example]:
    """`assessed` carries the risk score that the fine-tuned Vulnerability Agent gave each pair."""
    uses_risk = "r_hat" in agent.template.fields
    contributions = None
    if agent.schema.trace:
        cap = int(round(cfg.params.environment.patch_history_months * 365.25 / 12))
        features = encode_contextual(assessed, assessed.r_hat.to_numpy(), cap)
        contributions = exposure_contributions(features, features, cfg.params.exposure)
    weights = inverse_frequency(list(assessed.kev))
    examples = []
    for i, pair in enumerate(assessed.to_dict("records")):
        values = contextual_values(pair, pair["r_hat"] if uses_risk else None, cfg.params.agents)
        trace = None if contributions is None else reference_trace(
            values, contributions[i], CA_FIELDS, CA_LABELS, cfg.params.explain.trace.cited_fields)
        examples.append(Example(agent.template.render(values),
                                contextual_completion(pair, values, cfg, trace), float(weights[i])))
    return examples


def single_examples(cfg, agent, corpus: Corpus, environment: Environment, split: str) -> list[Example]:
    pairs = environment.split(split)
    weights = inverse_frequency(list(pairs.kev))
    examples = []
    for pair, weight in zip(pairs.to_dict("records"), weights):
        record = corpus.record(pair["cve_id"])
        values = {**contextual_values(pair, None, cfg.params.agents), **vulnerability_values(record, cfg.params.agents)}
        examples.append(Example(agent.template.render(values), single_completion(record, pair, values, cfg),
                                float(weight)))
    return examples


def action_labels(cfg, pairs: pd.DataFrame) -> list[str]:
    """d_i: Equation (25) evaluated on ground truth (Section 5.2).

    The recorded exploitation status replaces r-hat, exp_gt replaces the predicted exposure
    and pi_sw replaces the predicted regression risk. Ground truth carries no reliability
    estimate, so the two terms of Equation (24) weigh the same.
    """
    utility = ActionUtility(cfg.params.decision)
    return [utility.best(0.5 * (float(kev) + exposure), rate)
            for kev, exposure, rate in zip(pairs.kev, pairs.exp_gt, pairs.pi_sw)]


def supervisor_examples(cfg, agent, assessed: pd.DataFrame, decisions: pd.DataFrame, vectors: dict
                        ) -> list[Example]:
    """Instances built from the packages that the task agents produced on the pairs."""
    actions = action_labels(cfg, assessed)
    weights = inverse_frequency(actions)
    examples = []
    rows = zip(assessed.to_dict("records"), decisions.to_dict("records"), actions, weights)
    for i, (pair, decision, action, weight) in enumerate(rows):
        if decision["halted"]:
            continue                          # there is no decision to imitate
        shap, lime = split_artefacts(vectors, i)
        technical, plain = reference_explanations(decision, pair, action, pair["control_category"], shap,
                                                  cfg.params.decision.risk_bands)
        examples.append(Example(
            agent.template.render(supervisor_values(decision, pair, shap, lime)),
            supervisor_completion(decision, action, pair["control_category"], technical, plain, cfg), float(weight)))
    return examples


def worked_examples(cfg, agent: str) -> str:
    """Examples of the revised prompts, drawn from the fine-tuning split.

    One record per confidence class for the Vulnerability Agent (exploited, public exploit
    only, neither), and pairs of high, median and low exposure for the Contextual Awareness Agent.
    """
    from ..agents.prompts import load_template
    corpus, environment = Corpus(cfg), Environment(cfg)
    count = cfg.params.agents.worked_examples
    fields = load_template(cfg, "original", agent)
    body = fields.body.split("INPUT FORMAT:\n")[1].split("\n\n")[0]
    shown = []
    if agent == "vulnerability_agent":
        records = corpus.split("finetune")
        groups = [[r for r in records if r.kev], [r for r in records if r.poc and not r.kev],
                  [r for r in records if not r.poc and not r.kev]]
        for group in groups[:count]:
            if not group:
                raise ValueError("the fine-tuning split lacks a record for one of the worked examples "
                                 "(exploited, public exploit only, neither)")
            record = sorted(group, key=lambda r: (r.epss, r.cve_id))[len(group) // 2]
            values = vulnerability_values(record, cfg.params.agents)
            shown.append((values, vulnerability_completion(record, values, cfg).text))
    else:
        pairs = environment.split("finetune").sort_values(["exp_gt", "pair_id"])
        for quantile in np.linspace(0.95, 0.05, count):
            pair = pairs.iloc[int(quantile * (len(pairs) - 1))].to_dict()
            values = contextual_values(pair, risk_target(corpus.record(pair["cve_id"])), cfg.params.agents)
            shown.append((values, contextual_completion(pair, values, cfg).text))
    # one line per example, which keeps the prompt within the sequence length
    # used for training; the identifiers carry no evidence and are left out
    compact = "; ".join(re.sub(r"\s*:\s*", ": ", line.strip(), count=1) for line in body.splitlines()
                        if "_id}" not in line)
    blocks = []
    for number, (values, answer) in enumerate(shown, 1):
        text = compact
        for name, value in values.items():
            text = text.replace("{" + name + "}", value)
        blocks.append(f"  {number}. {text}\n     Answer: {answer}")
    return "\n".join(blocks)
