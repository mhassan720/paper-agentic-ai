"""Counterfactual explanations by exhaustive search (Equation 7, Section 3.7)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from ..data.features import CA_FIELDS
from ..data.records import Zone
from ..environment.exposure import control_coverage


@dataclass(frozen=True)
class Change:
    """One admissible change of the environment, as new values of the pair's fields."""

    kind: str
    detail: str
    cost: float
    values: tuple[tuple[str, Any], ...]

    def apply(self, pair: Mapping[str, Any]) -> dict[str, Any]:
        return {**pair, **dict(self.values)}

    def describe(self) -> str:
        return f"{self.kind.replace('_', ' ')}: {self.detail}"


def admissible_changes(pair: Mapping[str, Any], zones: dict[str, Zone], families: list[str], settings
                       ) -> list[Change]:
    """Activate a control family, remove external reachability, relocate, or patch."""
    costs, changes = settings.costs, []
    active = [c for c in pair["active_controls"].split("|") if c]
    relevant = pair["relevant_controls"].split("|")
    for family in families:
        if family not in active:
            new = active + [family]
            changes.append(Change("activate_control", family, costs.activate_control, (
                ("active_controls", "|".join(new)), ("ctrl_cov", control_coverage(new, relevant)))))
    zone = zones[pair["zone"]]
    if pair["ext_reachable"]:
        internal = [z.reach for z in zones.values() if not z.external and z.reach <= zone.reach]
        changes.append(Change("remove_external_reachability", zone.name, costs.remove_external_reachability, (
            ("ext_reachable", False), ("reach", max(internal, default=zone.reach)))))
    for name in zone.adjacent:
        other = zones[name]
        changes.append(Change("relocate_asset", name, costs.relocate_asset, (
            ("zone", name), ("reach", other.reach), ("ext_reachable", other.external),
            ("n_adjacent", len(other.adjacent)))))
    changes.append(Change("apply_patch", pair["product"], costs.apply_patch,
                          (("sw_match", 0.0), ("patch_recency", 0.0), ("installed", f"{pair['product']} (patched)"))))
    return changes[:settings.max_candidates]


@dataclass(frozen=True)
class Counterfactual:
    change: Change
    predicted: float                    # exposure recomputed with the reference function

    def summary(self) -> str:
        return f"{self.change.describe()} lowers exposure to {self.predicted:.2f}"


class CounterfactualSearch:
    """Holds the candidate changes of a set of pairs; evaluates them with any exposure function."""

    def __init__(self, pairs: list[Mapping[str, Any]], features: np.ndarray,
                 zones: dict[str, dict[str, Zone]], families: list[str], explain_settings,
                 medium_band: float) -> None:
        """`zones` holds the topology of each environment, by the `source` of the pair."""
        self.settings, self.limit = explain_settings.counterfactual, medium_band
        self.changes = [admissible_changes(p, zones[p["source"]], families, self.settings) for p in pairs]
        columns = {name: i for i, name in enumerate(CA_FIELDS)}
        self.matrices = []
        for row, changes in zip(features, self.changes):
            matrix = np.repeat(row[None], len(changes), axis=0)
            for line, change in zip(matrix, changes):
                for name, value in change.values:
                    if name in columns:
                        line[columns[name]] = float(value)
            self.matrices.append(matrix)

    def solve(self, rows: np.ndarray, function) -> list[Counterfactual | None]:
        """Lowest-cost change per pair with an exposure below the medium band.

        The loss L(f(x'), y') is the distance of the new exposure to the target region. It is
        zero for every accepted candidate, so lambda only orders candidates of equal cost.
        """
        blocks = [self.matrices[i] for i in rows]
        predictions = np.split(function(np.concatenate(blocks)), np.cumsum([len(b) for b in blocks])[:-1])
        found = []
        for index, exposure in zip(rows, predictions):
            accepted = [(change.cost, self.settings["lambda"] * float(value), position)
                        for position, (change, value) in enumerate(zip(self.changes[index], exposure))
                        if value < self.limit]
            if not accepted:
                found.append(None)
                continue
            position = min(accepted)[2]
            found.append(Counterfactual(self.changes[index][position], float(exposure[position])))
        return found
