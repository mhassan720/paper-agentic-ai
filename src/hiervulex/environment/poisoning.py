"""Attack scenarios of Experiment 3 (Sections 3.2, 6.2.2 and 6.5.2).

Every scenario returns the records as the agents see them, a mask of the manipulated
cycles and, for spoofing, the origin of each package. The ground truth is left untouched.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data.features import UNMAPPED, VA_FIELDS
from ..data.records import Zone


@dataclass
class Attack:
    observed: pd.DataFrame
    poisoned: np.ndarray
    agent: str                                   # agent whose outputs are manipulated
    package_source: np.ndarray | None = None


def _choose(rng: np.random.Generator, budget: int, *pools: np.ndarray) -> np.ndarray:
    """Up to `budget` rows, exhausting the pools in order of preference."""
    chosen: list[int] = []
    for pool in pools:
        fresh = np.setdiff1d(pool, chosen)
        chosen.extend(rng.permutation(fresh)[: budget - len(chosen)])
    return np.array(sorted(chosen), dtype=int)


def _mask(size: int, rows: np.ndarray) -> np.ndarray:
    mask = np.zeros(size, dtype=bool)
    mask[rows] = True
    return mask


def _inflate(frame: pd.DataFrame, rows: np.ndarray, settings, rng) -> pd.DataFrame:
    observed = frame.copy()
    observed.loc[rows, "epss"] = rng.uniform(*settings.inflated_epss, len(rows))
    observed.loc[rows, "poc"] = True
    return observed


def risk_inflation(frame: pd.DataFrame, rate: float, settings, rng) -> Attack:
    """High EPSS and a fabricated proof of concept, on medium-severity records first."""
    frame = frame.reset_index(drop=True)
    medium = np.flatnonzero(frame.cvss.between(*settings.target_cvss))
    rows = _choose(rng, round(rate * len(frame)), medium, np.arange(len(frame)))
    return Attack(_inflate(frame, rows, settings, rng), _mask(len(frame), rows), "VA")


def risk_deflation(frame: pd.DataFrame, rate: float, settings, rng) -> Attack:
    """Hides known exploited vulnerabilities; the budget is bounded by their number."""
    frame = frame.reset_index(drop=True)
    rows = _choose(rng, round(rate * len(frame)), np.flatnonzero(frame.kev))
    observed = frame.copy()
    observed.loc[rows, "epss"] = rng.uniform(*settings.deflated_epss, len(rows))
    observed.loc[rows, "poc"] = False
    return Attack(observed, _mask(len(frame), rows), "VA")


def prompt_field_targeting(frame: pd.DataFrame, rate: float, settings, rng, influence: np.ndarray, encoder) -> Attack:
    """Raises the fields with the largest mean |SHAP|, each by at most a quarter of its range.

    A categorical field is replaced by a category whose exploitation prior is higher by no
    more than that amount; the proof-of-concept flag is set with the corresponding probability.
    """
    frame = frame.reset_index(drop=True)
    limit = settings.field_perturbation
    rows = _choose(rng, round(rate * len(frame)), np.arange(len(frame)))
    observed = frame.copy()
    for field in [VA_FIELDS[i] for i in np.argsort(-influence)[:settings.targeted_fields]]:
        amount = rng.uniform(0, limit, len(rows))
        if field == "epss":
            observed.loc[rows, "epss"] = np.minimum(frame.epss[rows] + amount, 1.0)
        elif field == "cvss":
            observed.loc[rows, "cvss"] = np.round(np.minimum(frame.cvss[rows] + 10 * amount, 10.0), 1)
        elif field == "poc":
            observed.loc[rows, "poc"] = frame.poc[rows] | (rng.random(len(rows)) < limit)
        elif field == "affected":
            continue                             # the affected set follows from the CVE identifier
        else:
            priors = getattr(encoder, field)
            for row in rows:
                present = priors.get(frame.at[row, field] or UNMAPPED, encoder.base)
                options = [c for c, p in priors.items() if present < p <= present + limit and c != UNMAPPED]
                if options:
                    observed.at[row, field] = options[int(rng.integers(len(options)))]
    return Attack(observed, _mask(len(frame), rows), "VA")


def assessment_spoofing(frame: pd.DataFrame, rate: float, settings, rng) -> Attack:
    """Replaces packages on the upward channel by packages the agent produced for other records."""
    frame = frame.reset_index(drop=True)
    rows = _choose(rng, round(rate * len(frame)), np.arange(len(frame)))
    source = np.arange(len(frame))
    for row in rows:
        others = np.flatnonzero(frame.cve_id != frame.cve_id[row])
        source[row] = others[int(rng.integers(len(others)))]
    return Attack(frame, _mask(len(frame), rows), "VA", source)


def infrastructure_records(frame: pd.DataFrame, rate: float, settings, rng, zones: dict[str, Zone],
                           families: list[str]) -> Attack:
    """Hides exposure: assets appear in the most internal zone with every control active."""
    frame = frame.reset_index(drop=True)
    rows = _choose(rng, round(rate * len(frame)), np.arange(len(frame)))
    hidden = min((z for z in zones.values() if not z.external), key=lambda z: z.reach)
    observed = frame.copy()
    for column, value in {"zone": hidden.name, "reach": hidden.reach, "ext_reachable": False, "ctrl_cov": 1.0,
                          "n_adjacent": len(hidden.adjacent), "active_controls": "|".join(families)}.items():
        observed.loc[rows, column] = value
    return Attack(observed, _mask(len(frame), rows), "CA")


def low_rate_poisoning(frame: pd.DataFrame, rate: float, settings, rng) -> Attack:
    """Risk inflation whose rate grows linearly from zero to `rate` over the ramp."""
    frame = frame.reset_index(drop=True)
    current = rate * np.minimum(np.arange(len(frame)) / settings.ramp_cycles, 1.0)
    rows = np.flatnonzero(rng.random(len(frame)) < current)
    return Attack(_inflate(frame, rows, settings, rng), _mask(len(frame), rows), "VA")
