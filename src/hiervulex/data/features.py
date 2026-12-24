"""Numeric encodings of the agents' structured inputs (Section 3.7) and bandit arms."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from .records import VulnerabilityRecord
from .storage import read_json, write_json

VA_FIELDS = ["cvss", "epss", "poc", "cwe", "technique", "affected"]
CA_FIELDS = ["sw_match", "reach", "ext_reachable", "crit", "ctrl_cov", "n_adjacent",
             "disruption_rate", "patch_recency", "r_hat", "epss"]
UNMAPPED = "none"


class FeatureEncoder:
    """Six-field encoding of v, with exploitation priors for CWE and ATT&CK technique.

    The priors are smoothed exploitation rates estimated on the fine-tuning split only.
    """

    def __init__(self, base: float, cwe: dict[str, float], technique: dict[str, float],
                 epss_edges: list[float]) -> None:
        self.base, self.cwe, self.technique, self.epss_edges = base, cwe, technique, epss_edges

    @classmethod
    def fit(cls, records: list[VulnerabilityRecord], strength: float,
            quantiles: list[float]) -> "FeatureEncoder":
        base = float(np.mean([r.kev for r in records]))

        def rates(values: list[str]) -> dict[str, float]:
            total, hits = Counter(values), Counter(v for v, r in zip(values, records) if r.kev)
            return {v: (hits[v] + strength * base) / (n + strength) for v, n in total.items()}

        return cls(base, rates([r.cwe for r in records]), rates([r.technique or UNMAPPED for r in records]),
                   [float(q) for q in np.quantile([r.epss for r in records], quantiles)])

    def save(self, path) -> None:
        write_json(path, vars(self))

    @classmethod
    def load(cls, path) -> "FeatureEncoder":
        return cls(**read_json(path, "hiervulex environment"))

    def encode(self, frame: pd.DataFrame) -> np.ndarray:
        """One row of VA_FIELDS per row of `frame` (a pair table or :func:`record_table`)."""
        technique = frame.technique.fillna(UNMAPPED)
        return np.column_stack([
            frame.cvss, frame.epss, frame.poc.astype(float),
            frame.cwe.map(self.cwe).fillna(self.base), technique.map(self.technique).fillna(self.base),
            np.log1p(frame.n_products)]).astype(float)

    def epss_quartile(self, epss: float) -> int:
        return int(np.searchsorted(self.epss_edges, epss, side="right"))


def record_table(records: list[VulnerabilityRecord]) -> pd.DataFrame:
    """The fields of v that the encodings and baselines use, one row per record."""
    return pd.DataFrame([{"cve_id": r.cve_id, "cvss": r.cvss, "epss": r.epss, "poc": r.poc, "cwe": r.cwe,
                          "technique": r.technique, "n_products": len(r.products), "kev": r.kev}
                         for r in records])


def encode_contextual(frame: pd.DataFrame, r_hat: np.ndarray, recency_cap: int) -> np.ndarray:
    """One row of CA_FIELDS per pair; a product without recorded patch gets the longest recency."""
    return np.column_stack([
        frame.sw_match, frame.reach, frame.ext_reachable.astype(float), frame.crit, frame.ctrl_cov,
        frame.n_adjacent, frame.disruption_rate, frame.patch_recency.fillna(recency_cap),
        r_hat, frame.epss]).astype(float)


def criticality_bucket(criticality: float, buckets: dict) -> str:
    if criticality > buckets["high"]:
        return "high"
    return "medium" if criticality >= buckets["medium"] else "low"
