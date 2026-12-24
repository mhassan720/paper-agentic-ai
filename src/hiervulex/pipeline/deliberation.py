"""Calls the Supervisor Agent on verified packages and writes the decision records."""

from __future__ import annotations

import pandas as pd

from ..supervisor.record import decision_record, split_artefacts, supervisor_values


def deliberate(runtime, assessed: pd.DataFrame, decisions: pd.DataFrame, vectors: dict, agent=None) -> list[dict]:
    """One record per decision.

    The Supervisor Agent receives the packages and the trust flags. It recommends a control
    category and writes both explanations. An action that differs from the action of the policy
    is kept as a flagged alternative and never replaces it.
    """
    agent = agent or runtime.factory.supervisor()
    pairs, rows = assessed.to_dict("records"), decisions.to_dict("records")
    artefacts = [split_artefacts(vectors, i) for i in range(len(rows))]
    outputs = agent.run([supervisor_values(d, p, *a) for d, p, a in zip(rows, pairs, artefacts)])
    snapshot, bands = runtime.snapshot(), runtime.cfg.params.decision.risk_bands
    return [decision_record(d, p, o.values, *a, snapshot, bands) for d, p, o, a in zip(rows, pairs, outputs, artefacts)]
