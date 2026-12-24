"""Organisational environment generator (Section 6.2.2).

The population is produced from the corpus and a seed, so that it can be regenerated and
does not have to be distributed.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
from scipy import stats

from ..data.records import AssetRecord, Installed, PatchEvent, VulnerabilityRecord, Zone


def configured_zones(environment: dict) -> dict[str, Zone]:
    return {name: Zone(name, z["reach"], z["external"], tuple(z["adjacent"]))
            for name, z in environment["zones"].items()}


class ProductCatalogue:
    """Product popularity and the versions known for each product, both read from the corpus."""

    def __init__(self, records: list[VulnerabilityRecord]) -> None:
        frequency: Counter = Counter()
        versions: dict[tuple[str, str], set[str]] = defaultdict(set)
        for record in records:
            frequency.update(record.products)
            for entry in record.affected:
                for value in (entry.version, entry.start_including, entry.start_excluding,
                              entry.end_including, entry.end_excluding):
                    if value and value not in ("*", "-"):
                        versions[entry.key].add(value)
        self.products = sorted(frequency)
        weights = np.array([frequency[p] for p in self.products], dtype=float)
        self.probability = weights / weights.sum()
        self.versions = {p: sorted(v) for p, v in versions.items()}

    def sample(self, count: int, rng: np.random.Generator) -> list[Installed]:
        chosen = rng.choice(len(self.products), size=count, replace=False, p=self.probability)
        software = []
        for index in chosen:
            vendor, product = self.products[index]
            known = self.versions.get((vendor, product))
            software.append(Installed(vendor, product, str(rng.choice(known)) if known else None))
        return software


def truncated_beta(a: float, b: float, low: float, high: float, size: int,
                   rng: np.random.Generator) -> np.ndarray:
    """Beta(a, b) restricted to [low, high], sampled by inverting its distribution function."""
    distribution = stats.beta(a, b)
    return distribution.ppf(rng.uniform(distribution.cdf(low), distribution.cdf(high), size))


def product_disruption_rates(products: list[tuple[str, str]], bounds: list[float],
                             rng: np.random.Generator) -> dict[tuple[str, str], float]:
    """pi_sw: the assumed disruption rate of patching each product."""
    return dict(zip(products, rng.uniform(bounds[0], bounds[1], len(products))))


def generate_population(records: list[VulnerabilityRecord], cfg, rng: np.random.Generator
                        ) -> tuple[list[AssetRecord], dict[tuple[str, str], float]]:
    env = cfg.params.environment
    families = cfg.taxonomy.control_families
    catalogue = ProductCatalogue(records)
    rates = product_disruption_rates(catalogue.products, env.disruption_rate, rng)
    zone_names = list(env.zones)
    base = np.array([env.zones[z].probability for z in zone_names])
    horizon = int(round(env.patch_history_months * 365.25 / 12))
    assets = []
    for profile_name, profile in env.profiles.items():
        size = env.assets_per_profile
        zones = rng.choice(zone_names, size=size, p=base + np.array(profile.zone_offset))
        a, b = np.array(env.criticality_beta) + np.array(profile.beta_offset)
        criticality = truncated_beta(a, b, *env.criticality_range, size, rng)
        active = rng.random((size, len(families))) < env.control_probability + profile.control_offset
        components = rng.integers(env.components_per_asset[0], env.components_per_asset[1] + 1, size)
        for i in range(size):
            software = catalogue.sample(int(components[i]), rng)
            patched = rng.integers(0, len(software), env.patches_per_asset)
            days = rng.integers(1, horizon + 1, env.patches_per_asset)
            uniform = rng.random(env.patches_per_asset)
            history = [PatchEvent(software[j].vendor, software[j].product,
                                  bool(u < rates[software[j].key]), int(d))
                       for j, d, u in zip(patched, days, uniform)]
            assets.append(AssetRecord(
                asset_id=f"{profile_name}-{i:04d}", group=profile_name, source="generated",
                zone=str(zones[i]), criticality=float(criticality[i]), software=software,
                controls=[f for f, on in zip(families, active[i]) if on],
                patches=sorted(history, key=lambda p: p.days_ago)))
    return assets, rates
