"""Task-tier inference over a table of vulnerability-asset pairs (Section 5.3.1)."""

from __future__ import annotations

from dataclasses import replace
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ..agents.agent import Agent, AgentOutput
from ..agents.prompts import contextual_values, vulnerability_values
from ..data.records import VulnerabilityRecord
from ..explain.attention import AttentionReader

OBSERVED = ["epss", "poc", "cvss", "cwe", "technique"]


def observed_record(record: VulnerabilityRecord, row) -> VulnerabilityRecord:
    """The record as it reaches the agent; the row can hold shifted or manipulated values."""
    technique = row.technique if isinstance(row.technique, str) else None
    return replace(record, epss=float(row.epss), poc=bool(row.poc), cvss=float(row.cvss), cwe=row.cwe,
                   technique=technique)


class Assessor:
    """Runs the Vulnerability Agent and then the Contextual Awareness Agent."""

    def __init__(self, cfg, records: Mapping[str, VulnerabilityRecord], vulnerability: Agent,
                 contextual: Agent, attention: AttentionReader | None) -> None:
        self.cfg, self.records = cfg, records
        self.vulnerability, self.contextual, self.attention = vulnerability, contextual, attention
        self.uses_risk = "r_hat" in contextual.template.fields

    def urgency(self, frame: pd.DataFrame) -> list[AgentOutput]:
        values = [vulnerability_values(observed_record(self.records[row.cve_id], row), self.cfg.params.agents)
                  for row in frame[["cve_id", *OBSERVED]].itertuples(index=False)]
        return self.vulnerability.run(values)

    def exposure(self, frame: pd.DataFrame, r_hat: Sequence[float]) -> tuple[list, list[AgentOutput]]:
        values = [contextual_values(row, risk if self.uses_risk else None, self.cfg.params.agents)
                  for row, risk in zip(frame.to_dict("records"), r_hat)]
        prompts = self.contextual.prompts(values)
        return prompts, self.contextual.complete(prompts)

    def assess(self, frame: pd.DataFrame) -> pd.DataFrame:
        """The pairs with the outputs of both agents appended."""
        frame = frame.reset_index(drop=True)
        columns = ["cve_id", *OBSERVED]
        keys = pd.util.hash_pandas_object(frame[columns].astype(str), index=False)
        codes, first = np.unique(keys, return_index=True)
        outputs = self.urgency(frame.iloc[first])
        va = [outputs[i] for i in np.searchsorted(codes, keys)]
        r_hat = np.array([o.values["risk_score"] for o in va])
        prompts, ca = self.exposure(frame, r_hat)
        result = frame.assign(
            r_hat=r_hat, exp_hat=[o.values["exposure_score"] for o in ca],
            rho_hat=[o.values["regression_risk"] for o in ca],
            reported_va=[o.values["confidence"] for o in va], reported_ca=[o.values["confidence"] for o in ca],
            reasoning_va=[o.values["reasoning"] for o in va], reasoning_ca=[o.values["reasoning"] for o in ca],
            tokens_va=[o.tokens for o in va], tokens_ca=[o.tokens for o in ca],
            review=[a.review or b.review for a, b in zip(va, ca)],
            contradiction_va=[o.contradiction for o in va], contradiction_ca=[o.contradiction for o in ca])
        if self.attention is not None:
            weights = self.attention.weights(self.contextual, prompts, ca)
            fields = [f for f in self.cfg.params.explain.attention.fields if f in self.contextual.template.fields]
            for index, field in enumerate(fields):
                result[f"att_{field}"] = weights[:, index]
        return result
