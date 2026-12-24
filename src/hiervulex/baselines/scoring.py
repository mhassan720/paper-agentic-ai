"""Record-level baselines without a language model agent (Section 6.2.5).

Every baseline follows the same protocol: fit on the fine-tuning split, return one score per
vulnerability. Decision thresholds are set by the caller on the calibration split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.features import FeatureEncoder, record_table
from ..data.records import VulnerabilityRecord


class CVSSOnly:
    """Ranking by CVSS base score; the top k are treated as high priority."""

    name = "CVSS-only"

    def fit(self, records: list[VulnerabilityRecord]) -> "CVSSOnly":
        return self

    def score(self, records: list[VulnerabilityRecord]) -> np.ndarray:
        return np.array([r.cvss for r in records]) / 10.0


class CalibratedCVSSEPSS:
    """Logistic combination of the CVSS base score and the EPSS probability."""

    name = "CVSS+EPSS (cal.)"

    @staticmethod
    def _design(records: list[VulnerabilityRecord]) -> np.ndarray:
        return np.array([[r.cvss / 10.0, r.epss] for r in records])

    def fit(self, records: list[VulnerabilityRecord]) -> "CalibratedCVSSEPSS":
        from sklearn.linear_model import LogisticRegression
        self.model = LogisticRegression(C=np.inf).fit(self._design(records), [r.kev for r in records])
        return self

    def score(self, records: list[VulnerabilityRecord]) -> np.ndarray:
        return self.model.predict_proba(self._design(records))[:, 1]


class XGBoost:
    """Gradient-boosted trees on the structured vector v of Equation (1)."""

    name = "XGBoost"

    def __init__(self, params, encoder: FeatureEncoder) -> None:
        self.params, self.encoder = params, encoder

    def fit(self, records: list[VulnerabilityRecord]) -> "XGBoost":
        from xgboost import XGBClassifier
        labels = np.array([r.kev for r in records], dtype=int)
        self.model = XGBClassifier(
            **self.params.baselines.xgboost, scale_pos_weight=float((labels == 0).sum() / labels.sum()),
            random_state=self.params.base_seed, eval_metric="logloss")
        self.model.fit(self.encoder.encode(record_table(records)), labels)
        return self

    def score(self, records: list[VulnerabilityRecord]) -> np.ndarray:
        return self.model.predict_proba(self.encoder.encode(record_table(records)))[:, 1]


class SecureBERTCVE:
    """SecureBERT fine-tuned to classify exploitation from the CVE description."""

    name = "SecureBERT-CVE"

    def __init__(self, cfg) -> None:
        self.cfg, self.settings = cfg, cfg.params.baselines.securebert
        self.directory = cfg.work("adapters", "securebert", "classifier")

    def _batches(self, records, tokenizer, device, order):
        size = self.settings.batch_size
        for start in range(0, len(order), size):
            rows = order[start:start + size]
            batch = tokenizer([records[i].description for i in rows], truncation=True, padding=True,
                              max_length=self.settings.max_length, return_tensors="pt")
            yield rows, batch.to(device)

    def fit(self, records: list[VulnerabilityRecord]) -> "SecureBERTCVE":
        if (self.directory / "config.json").is_file():
            return self
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
        torch.manual_seed(self.cfg.params.base_seed)
        rng = np.random.default_rng(self.cfg.params.base_seed)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        base = self.cfg.model("securebert")
        tokenizer = AutoTokenizer.from_pretrained(base)
        model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=2).to(device)
        labels = torch.tensor([int(r.kev) for r in records])
        frequency = torch.bincount(labels, minlength=2).float()
        loss = torch.nn.CrossEntropyLoss(weight=(len(labels) / (2 * frequency)).to(device))
        s = self.settings
        optimiser = torch.optim.AdamW(model.parameters(), lr=s.learning_rate, weight_decay=s.weight_decay)
        steps = -(-len(records) // s.batch_size) * s.epochs
        schedule = get_linear_schedule_with_warmup(optimiser, 0, steps)
        for _ in range(s.epochs):
            model.train()
            for rows, batch in self._batches(records, tokenizer, device, rng.permutation(len(records))):
                optimiser.zero_grad(set_to_none=True)
                loss(model(**batch).logits.float(), labels[rows].to(device)).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()
                schedule.step()
        model.save_pretrained(self.directory)
        tokenizer.save_pretrained(self.directory)
        return self

    def score(self, records: list[VulnerabilityRecord]) -> np.ndarray:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(self.directory)
        model = AutoModelForSequenceClassification.from_pretrained(self.directory).to(device).eval()
        scores = []
        with torch.inference_mode():
            for _, batch in self._batches(records, tokenizer, device, np.arange(len(records))):
                scores.append(torch.softmax(model(**batch).logits.float(), dim=-1)[:, 1].cpu().numpy())
        return np.concatenate(scores)
