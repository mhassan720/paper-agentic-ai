"""Record types of the data model (Section 3.1, Equations 1 and 2)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class AffectedProduct:
    """One vulnerable product entry of S_aff, with the version constraint published by NVD."""

    vendor: str
    product: str
    version: str = "*"                 # exact version, "*" (any) or "-" (not applicable)
    start_including: str | None = None
    start_excluding: str | None = None
    end_including: str | None = None
    end_excluding: str | None = None

    @property
    def key(self) -> tuple[str, str]:
        return self.vendor, self.product

    @property
    def has_range(self) -> bool:
        return any((self.start_including, self.start_excluding,
                    self.end_including, self.end_excluding))


@dataclass
class VulnerabilityRecord:
    """v = (cvss, e, p, t, cwe, S_aff) of Equation (1) with its provenance fields."""

    cve_id: str
    published: str
    year: int
    description: str
    cvss: float | None
    cvss_vector: str | None
    epss: float | None
    poc: bool
    technique: str | None
    cwe: str | None
    affected: list[AffectedProduct]
    vendor_fix: bool
    kev: bool = False
    kev_date: str | None = None
    outlier: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "VulnerabilityRecord":
        data = dict(data)
        data["affected"] = [AffectedProduct(**a) for a in data["affected"]]
        return cls(**data)

    @property
    def products(self) -> list[tuple[str, str]]:
        return sorted({a.key for a in self.affected})


@dataclass(frozen=True)
class Installed:
    vendor: str
    product: str
    version: str | None

    @property
    def key(self) -> tuple[str, str]:
        return self.vendor, self.product


@dataclass(frozen=True)
class PatchEvent:
    """(p_i, r_i, d_i) of the patch history; `days_ago` is relative to the reference date."""

    vendor: str
    product: str
    disrupted: bool
    days_ago: int


@dataclass
class AssetRecord:
    """a = (zone, crit, sw_vers, ctrl, H_patch) of Equation (2)."""

    asset_id: str
    group: str                          # organisational profile, or use case subsystem
    source: str                         # "generated" or "use_case"
    zone: str
    criticality: float
    software: list[Installed]
    controls: list[str]
    patches: list[PatchEvent] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "AssetRecord":
        data = dict(data)
        data["software"] = [Installed(**s) for s in data["software"]]
        data["patches"] = [PatchEvent(**p) for p in data["patches"]]
        return cls(**data)


@dataclass(frozen=True)
class Zone:
    name: str
    reach: float
    external: bool
    adjacent: tuple[str, ...]
