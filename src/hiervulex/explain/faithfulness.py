"""Deletion tests and validation of counterfactuals (Section 3.7)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from ..agents.agent import Agent, AgentOutput

VA_PLACEHOLDERS = {"cvss": "cvss", "epss": "e", "poc": "p", "cwe": "cwe", "technique": "t", "affected": "S_aff"}


def masked_change(agent: Agent, values: Sequence[dict[str, str]], outputs: Sequence[AgentOutput],
                  fields: Sequence[Sequence[str]], score: str, token: str) -> np.ndarray:
    """Absolute change of the agent's score when the given prompt fields are masked."""
    masked = [{**v, **dict.fromkeys(names, token)} for v, names in zip(values, fields)]
    return np.array([abs(new.values[score] - old.values[score]) for new, old in zip(agent.run(masked), outputs)])


def deletion_test(agent: Agent, values: Sequence[dict[str, str]], outputs: Sequence[AgentOutput], attribution: np.ndarray,
                  placeholders: Sequence[str], score: str, token: str, count: int, rng: np.random.Generator) -> tuple[float, float]:
    """Mean change for the top fields by |attribution| and for as many random fields."""
    placeholders = np.array(placeholders)
    ranked = placeholders[np.argsort(-np.abs(attribution), axis=1, kind="stable")[:, :count]]
    random = np.array([rng.choice(placeholders, count, replace=False) for _ in values])
    return (float(masked_change(agent, values, outputs, ranked, score, token).mean()),
            float(masked_change(agent, values, outputs, random, score, token).mean()))


def counterfactual_validity(assessor, assessed: pd.DataFrame, search, surrogate, limit: float) -> tuple[float, int]:
    """Share of the returned counterfactuals confirmed by re-running the agent on the changed environment."""
    exposed = np.flatnonzero(assessed.exp_hat.to_numpy() >= limit)
    if not len(exposed):
        return float("nan"), 0
    found = search.solve(exposed, surrogate)
    kept = [(row, change) for row, change in zip(exposed, found) if change is not None]
    if not kept:
        return float("nan"), 0
    pairs = assessed.to_dict("records")
    changed = pd.DataFrame([change.change.apply(pairs[row]) for row, change in kept])
    _, outputs = assessor.exposure(changed, changed.r_hat)
    return float(np.mean([o.values["exposure_score"] < limit for o in outputs])), len(kept)
