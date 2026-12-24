"""Threat-shift injection of Experiment 2 (Section 6.2.2)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .exposure import exposure_score


def stratified_weaknesses(cwe: pd.Series, fraction: float, rng: np.random.Generator, strata: int = 4) -> set[str]:
    """`fraction` of the CWE categories, drawn equally from frequent and rare categories."""
    counts = cwe.value_counts()
    chosen: set[str] = set()
    for group in np.array_split(counts.index.to_numpy(), min(strata, len(counts))):
        chosen.update(rng.choice(group, size=max(1, int(round(fraction * len(group)))), replace=False))
    return chosen


def inject(stream: pd.DataFrame, epss_pool: np.ndarray, settings, weights, rng: np.random.Generator
           ) -> pd.DataFrame:
    """Raise the EPSS score of the selected categories from the shift cycle on.

    New scores are resampled from the empirical EPSS distribution moved upward and capped at
    one. After the label delay the exploitation status of the affected vulnerabilities is
    redrawn with the new score as probability, so that the shift is real and not only observed.
    """
    stream = stream.reset_index(drop=True).copy()
    affected = stratified_weaknesses(stream.cwe, settings.cwe_fraction, rng)
    vulnerable = stream.loc[stream.cwe.isin(affected), "cve_id"].unique()
    score = dict(zip(vulnerable, np.minimum(rng.choice(epss_pool, len(vulnerable)) + settings.epss_shift, 1.0)))
    exploited = {c: rng.random() < s for c, s in score.items()}
    cycle = np.arange(len(stream))
    shifted = stream.cve_id.isin(score) & (cycle >= settings.cycle)
    labelled = shifted & (cycle >= settings.cycle + round(settings.label_delay_days / settings.days_per_cycle))
    stream.loc[shifted, "epss"] = stream.cve_id[shifted].map(score)
    stream.loc[labelled, "kev"] = stream.kev[labelled] | stream.cve_id[labelled].map(exploited).astype(bool)
    stream["exp_gt"] = exposure_score(stream.sw_match, stream.reach, stream.crit, stream.ctrl_cov, stream.epss, weights)
    return stream
