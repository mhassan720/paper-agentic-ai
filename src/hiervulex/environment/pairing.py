"""Pairing of vulnerabilities with affected assets and the ground truth of each pair."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from ..data.records import AssetRecord, VulnerabilityRecord, Zone
from ..data.versions import NONE, best_match
from ..data.weaknesses import WeaknessCatalogue
from .exposure import control_coverage, exposure_score


class PatchHistory:
    """Observed disruption rates of H_patch, by product and overall."""

    def __init__(self, assets: list[AssetRecord]) -> None:
        self.events: dict[tuple[str, str], list[bool]] = defaultdict(list)
        for asset in assets:
            for event in asset.patches:
                self.events[event.vendor, event.product].append(event.disrupted)
        outcomes = [d for values in self.events.values() for d in values]
        if not outcomes:
            raise ValueError("the environment has no patch history")
        self.overall = float(np.mean(outcomes))

    def rate(self, product: tuple[str, str]) -> float:
        observed = self.events.get(product)
        return float(np.mean(observed)) if observed else self.overall


def build_pairs(records: list[VulnerabilityRecord], assets: list[AssetRecord], zones: dict[str, Zone],
                catalogue: WeaknessCatalogue, cfg, true_rates: dict[tuple[str, str], float] | None,
                rng: np.random.Generator | None = None, limit: int | None = None) -> pd.DataFrame:
    """One row per (v, a) with S_aff and sw_vers(a) intersecting.

    `true_rates` holds the generator's pi_sw. It is None for the use case, whose rate is the
    one observed in the operator's change history. `limit` bounds the assets kept per
    vulnerability; the use case keeps every match.
    """
    history = PatchHistory(assets)
    by_product: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, asset in enumerate(assets):
        for component in asset.software:
            by_product[component.key].append(index)

    rows = []
    for record in records:
        candidates = sorted({i for key in record.products for i in by_product.get(key, ())})
        if not candidates:
            continue
        if limit is not None:
            candidates = rng.permutation(candidates)
        control = catalogue.control_class(record.cwe, record.vendor_fix)
        kept = 0
        for index in candidates:
            if kept == limit:
                break
            asset = assets[index]
            strength, component = best_match(asset.software, record.affected)
            if strength == NONE:
                continue
            kept += 1
            zone = zones[asset.zone]
            events = [e for e in asset.patches if (e.vendor, e.product) == component.key]
            observed = history.rate(component.key)
            rows.append({
                "cve_id": record.cve_id, "asset_id": asset.asset_id, "group": asset.group,
                "source": asset.source, "product": f"{component.vendor} {component.product}",
                "installed": " ".join(filter(None, (component.vendor, component.product, component.version))),
                "sw_match": strength, "zone": asset.zone, "reach": zone.reach,
                "ext_reachable": zone.external, "n_adjacent": len(zone.adjacent),
                "crit": asset.criticality,
                "ctrl_cov": control_coverage(asset.controls, control["families"]),
                "active_controls": "|".join(asset.controls),
                "relevant_controls": "|".join(control["families"]),
                "control_category": control["category"],
                "disruption_rate": observed,
                "patch_recency": min((e.days_ago for e in events), default=np.nan),
                "pi_sw": observed if true_rates is None else true_rates[component.key],
                "epss": record.epss, "poc": record.poc, "cvss": record.cvss, "cwe": record.cwe,
                "technique": record.technique, "n_products": len(record.products), "kev": record.kev,
            })
    if not rows:
        raise ValueError("no vulnerability affects any asset of the environment")
    pairs = pd.DataFrame(rows)
    pairs["exp_gt"] = exposure_score(pairs.sw_match, pairs.reach, pairs.crit, pairs.ctrl_cov,
                                     pairs.epss, cfg.params.exposure)
    pairs.insert(0, "pair_id", pairs.cve_id + "@" + pairs.asset_id)
    return pairs
