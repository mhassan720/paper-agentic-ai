"""The eight systems of Experiment 1 behind one interface."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..baselines.llm import RAGLLM, average_pairs, single_agent_outputs, single_agent_urgency
from ..baselines.scoring import CalibratedCVSSEPSS, CVSSOnly, SecureBERTCVE, XGBoost
from ..evaluation.metrics import best_f1_threshold
from ..pipeline.loop import vulnerability_scores
from ..pipeline.protocol import Proposed, labels_of

PROPOSED = "HierVulEx"


def single_agent_scores(runtime, pairs: pd.DataFrame, cve_ids: list[str], model: str | None = None) -> pd.Series:
    risk, exposure = single_agent_outputs(runtime, pairs, model)
    paired = set(pairs.cve_id)
    urgency = pd.Series(np.nan, index=cve_ids)
    urgency.update(single_agent_urgency(runtime, [c for c in cve_ids if c not in paired], model))
    return vulnerability_scores(average_pairs(pairs, risk, exposure), urgency)


def flat_scores(runtime, pairs: pd.DataFrame, cve_ids: list[str], variant: str = "independent") -> pd.Series:
    """Two parallel agents whose outputs are averaged."""
    assessed = runtime.assessor(variant, attention=False).assess(pairs)
    return vulnerability_scores(average_pairs(assessed, assessed.r_hat, assessed.exp_hat),
                                runtime.urgency(cve_ids, variant=variant))


class Systems:
    """Fits the baselines on the fine-tuning split and their thresholds on the calibration split."""

    def __init__(self, runtime, record_level: bool = True) -> None:
        self.runtime, cfg = runtime, runtime.cfg
        finetune, calibration = runtime.corpus.split("finetune"), runtime.corpus.split("calibration")
        self.record_level = [] if not record_level else [
            CVSSOnly(), CalibratedCVSSEPSS(), XGBoost(cfg.params, runtime.environment.encoder),
            SecureBERTCVE(cfg), RAGLLM(runtime)]
        for system in self.record_level:
            system.fit(finetune)
        self.proposed = Proposed(runtime)
        labels = labels_of(calibration)
        scores = self.baseline_scores(calibration, runtime.environment.split("calibration"))
        self.thresholds = {name: best_f1_threshold(labels, s.to_numpy()) for name, s in scores.items()}
        self.thresholds[PROPOSED] = self.proposed.threshold

    def baseline_scores(self, records: list, pairs: pd.DataFrame) -> dict[str, pd.Series]:
        cve_ids = [r.cve_id for r in records]
        scores = {s.name: pd.Series(s.score(records), index=cve_ids) for s in self.record_level}
        scores["Single-Agent"] = single_agent_scores(self.runtime, pairs, cve_ids)
        scores["Flat Multi-Agent"] = flat_scores(self.runtime, pairs, cve_ids)
        return scores

    def scores(self, records: list, split: str) -> dict[str, pd.Series]:
        """Scores of every system for `records`, whose pairs are taken from `split`."""
        cve_ids = [r.cve_id for r in records]
        pairs = self.runtime.environment.split(split)
        pairs = pairs[pairs.cve_id.isin(cve_ids)].reset_index(drop=True)
        return {**self.baseline_scores(records, pairs), PROPOSED: self.proposed.scores(split, cve_ids)}
