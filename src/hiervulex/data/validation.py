"""Completeness check and statistical outlier filter of Phase 1 (Section 5.1)."""

from __future__ import annotations

import numpy as np

from .records import VulnerabilityRecord


def missing_fields(record: VulnerabilityRecord) -> list[str]:
    """Fields without which a record is not retained in the corpus."""
    values = {"cvss": record.cvss_vector, "epss": record.epss, "cwe": record.cwe,
              "affected": record.affected or None}
    return [name for name, value in values.items() if value is None]


def _logit(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, 1e-5, 1 - 1e-5)
    return np.log(clipped / (1 - clipped))


class OutlierFilter:
    """Flags records whose exploit probability is inconsistent with their other fields.

    EPSS is strongly right-skewed: on the raw scale z > 3 selects most exploited
    vulnerabilities, which are legitimate records. The z-score is therefore taken on the
    residual of logit(EPSS) after a linear fit on the CVSS score, the proof-of-concept
    indicator and the disclosure year, that is, on the part of the exploit probability
    that the rest of the record does not account for.
    """

    def __init__(self, z_threshold: float) -> None:
        self.z_threshold = z_threshold
        self.coefficients: np.ndarray | None = None
        self.mean = self.std = float("nan")

    @staticmethod
    def _design(records: list[VulnerabilityRecord]) -> tuple[np.ndarray, np.ndarray]:
        design = np.array([[1.0, r.cvss, float(r.poc), r.year] for r in records], dtype=float)
        return design, _logit(np.array([r.epss for r in records], dtype=float))

    def fit(self, records: list[VulnerabilityRecord]) -> "OutlierFilter":
        design, target = self._design(records)
        self.coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
        residual = target - design @ self.coefficients
        self.mean, self.std = float(residual.mean()), float(residual.std())
        return self

    def z_scores(self, records: list[VulnerabilityRecord]) -> np.ndarray:
        if self.coefficients is None:
            raise RuntimeError("the outlier filter has not been fitted")
        design, target = self._design(records)
        return np.abs(target - design @ self.coefficients - self.mean) / self.std

    def flags(self, records: list[VulnerabilityRecord]) -> np.ndarray:
        return self.z_scores(records) > self.z_threshold
