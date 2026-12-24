"""Exposure ground truth (Equation 3) and control coverage."""

from __future__ import annotations

from typing import Iterable

import numpy as np


def exposure_score(sw_match, reach, crit, ctrl_cov, epss, weights: dict):
    """exp_gt(v, a) of Equation (3); accepts scalars or aligned arrays."""
    return (weights["software_match"] * np.asarray(sw_match, dtype=float)
            + weights["reachability"] * np.asarray(reach, dtype=float)
            + weights["criticality"] * np.asarray(crit, dtype=float)
            + weights["control_gap"] * (1.0 - np.asarray(ctrl_cov, dtype=float))
            + weights["epss"] * np.asarray(epss, dtype=float))


def control_coverage(active: Iterable[str], relevant: Iterable[str]) -> float:
    """Fraction of the control families that address the weakness and are active on the asset."""
    relevant = set(relevant)
    return len(relevant & set(active)) / len(relevant)
