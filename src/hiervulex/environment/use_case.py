"""Reader for the operator export of the industrial use case (Section 6.1).

File and column definitions are in docs/DATA.md. Every violation is reported with its
file, because a silently coerced value would change the exposure ground truth.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import pandas as pd

from ..data.records import AssetRecord, Installed, PatchEvent, Zone
from ..data.sources import normalise_name

COLUMNS = {
    "asset_inventory": ["asset_id", "subsystem", "role", "operating_system", "lifecycle_status",
                        "criticality", "segment"],
    "segments": ["segment", "reach_factor", "externally_reachable"],
    "permitted_flows": ["source_segment", "destination_segment"],
    "software_inventory": ["asset_id", "vendor", "product", "version"],
    "change_history": ["change_id", "asset_id", "vendor", "product", "date", "service_impact"],
    "alerts": ["alert_id", "timestamp", "asset_id", "signature"],
    "triage_decisions": ["decision_id", "timestamp", "cve_id", "asset_id", "action",
                         "priority_band", "recommendation_accepted"],
}


class UseCaseError(ValueError):
    """The operator export does not follow docs/DATA.md."""


def read_table(cfg, name: str, extra: list[str] | None = None) -> pd.DataFrame:
    path = cfg.path(f"use_case.{name}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in COLUMNS.get(name, ["asset_id"]) + (extra or []) if c not in frame.columns]
    if missing:
        raise UseCaseError(f"{path}: missing columns {missing}")
    if frame.empty:
        raise UseCaseError(f"{path}: no rows")
    return frame


def _flags(frame: pd.DataFrame, column: str, name: str) -> pd.Series:
    values = frame[column].str.strip()
    if not values.isin(["0", "1"]).all():
        raise UseCaseError(f"{name}: column '{column}' must contain 0 or 1")
    return values == "1"


def _fractions(frame: pd.DataFrame, column: str, name: str) -> pd.Series:
    values = pd.to_numeric(frame[column], errors="coerce")
    if values.isna().any() or not values.between(0, 1).all():
        raise UseCaseError(f"{name}: column '{column}' must contain numbers in [0, 1]")
    return values


@dataclass
class UseCase:
    assets: list[AssetRecord]
    zones: dict[str, Zone]
    subsystems: dict[str, str]
    summary: dict

    @classmethod
    def load(cls, cfg) -> "UseCase":
        families = cfg.taxonomy.control_families
        inventory = read_table(cfg, "asset_inventory")
        if inventory.asset_id.duplicated().any():
            raise UseCaseError("asset_inventory: asset_id must be unique")
        known = set(inventory.asset_id)
        criticality = _fractions(inventory, "criticality", "asset_inventory")

        segments = read_table(cfg, "segments")
        reach = _fractions(segments, "reach_factor", "segments")
        external = _flags(segments, "externally_reachable", "segments")
        flows = read_table(cfg, "permitted_flows")
        neighbours: dict[str, set[str]] = defaultdict(set)
        for source, destination in zip(flows.source_segment, flows.destination_segment):
            if source != destination:
                neighbours[source].add(destination)
        zones = {s: Zone(s, float(r), bool(e), tuple(sorted(neighbours[s])))
                 for s, r, e in zip(segments.segment, reach, external)}
        undefined = (set(inventory.segment) | set(flows.source_segment)
                     | set(flows.destination_segment)) - set(zones)
        if undefined:
            raise UseCaseError(f"segments: no definition for {sorted(undefined)}")

        software = cls._by_asset(read_table(cfg, "software_inventory"), known, "software_inventory")
        coverage = read_table(cfg, "control_coverage", families).set_index("asset_id")
        absent = known - set(coverage.index)
        if absent:
            raise UseCaseError(f"control_coverage: no row for {sorted(absent)}")
        active = {f: _flags(coverage, f, "control_coverage") for f in families}

        changes = read_table(cfg, "change_history")
        dates = pd.to_datetime(changes.date, errors="coerce")
        if dates.isna().any():
            raise UseCaseError("change_history: column 'date' must contain ISO dates")
        changes = changes.assign(days_ago=(dates.max() - dates).dt.days,
                                 disrupted=_flags(changes, "service_impact", "change_history"))
        history = cls._by_asset(changes, known, "change_history")

        assets = []
        for row, crit in zip(inventory.itertuples(), criticality):
            installed = [Installed(normalise_name(s.vendor), normalise_name(s.product),
                                   s.version.strip() or None) for s in software.get(row.asset_id, [])]
            patches = [PatchEvent(normalise_name(p.vendor), normalise_name(p.product),
                                  bool(p.disrupted), int(p.days_ago)) for p in history.get(row.asset_id, [])]
            assets.append(AssetRecord(
                asset_id=row.asset_id, group=row.subsystem, source="use_case", zone=row.segment,
                criticality=float(crit), software=installed,
                controls=[f for f in families if active[f][row.asset_id]],
                patches=sorted(patches, key=lambda p: p.days_ago)))
        summary = {
            "hosts": len(assets), "subsystems": int(inventory.subsystem.nunique()),
            "segments": len(zones), "distinct_components": len({s.key for a in assets for s in a.software}),
            "control_families": len(families), "change_records": len(changes),
            "change_period_days": int(changes.days_ago.max()),
        }
        return cls(assets, zones, dict(zip(inventory.asset_id, inventory.subsystem)), summary)

    @staticmethod
    def _by_asset(frame: pd.DataFrame, known: set[str], name: str) -> dict[str, list]:
        unknown = set(frame.asset_id) - known
        if unknown:
            raise UseCaseError(f"{name}: asset_id not in the inventory: {sorted(unknown)[:5]}")
        grouped: dict[str, list] = defaultdict(list)
        for row in frame.itertuples():
            grouped[row.asset_id].append(row)
        return grouped


def load_alerts(cfg) -> pd.DataFrame:
    frame = read_table(cfg, "alerts")
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    return frame.sort_values("timestamp", kind="stable").reset_index(drop=True)


def load_triage(cfg) -> pd.DataFrame:
    frame = read_table(cfg, "triage_decisions")
    unknown = set(frame.action) - set(cfg.params.decision.actions)
    if unknown:
        raise UseCaseError(f"triage_decisions: unknown actions {sorted(unknown)}")
    bands = {*cfg.params.decision.risk_bands, "low"}
    if set(frame.priority_band) - bands:
        raise UseCaseError(f"triage_decisions: priority_band must be one of {sorted(bands)}")
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    frame["recommendation_accepted"] = _flags(frame, "recommendation_accepted", "triage_decisions")
    return frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
