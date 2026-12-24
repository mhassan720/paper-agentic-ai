"""CWE hierarchy, technique mapping and weakness classes."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from pathlib import Path

from . import sources


class WeaknessCatalogue:
    """Resolves a CWE to its family, its ATT&CK technique and its control class."""

    def __init__(self, parents: dict[str, list[str]], names: dict[str, str],
                 capec: dict[str, tuple[set[str], set[str]]], techniques: dict[str, str],
                 taxonomy: dict) -> None:
        self.parents, self.names, self.techniques = parents, names, techniques
        self.classes = taxonomy["weakness_classes"]
        self.by_cwe: dict[str, Counter] = {}
        for weaknesses, mapped in capec.values():
            # techniques that ATT&CK has revoked since the CAPEC release are dropped
            valid = [t for t in mapped if t in techniques]
            for cwe in weaknesses:
                self.by_cwe.setdefault(cwe, Counter()).update(valid)
        self.ancestors = lru_cache(maxsize=None)(self._ancestors)
        self.technique = lru_cache(maxsize=None)(self._technique)

    @classmethod
    def load(cls, cfg) -> "WeaknessCatalogue":
        parents, names = sources.read_cwe_parents(Path(cfg.path("raw.cwe_xml")))
        return cls(parents, names, sources.read_capec(cfg.path("raw.capec_file")),
                   sources.read_attack_techniques(cfg.path("raw.attack_stix")), cfg.taxonomy)

    def _ancestors(self, cwe: str) -> tuple[str, ...]:
        """The CWE followed by its ancestors, nearest first."""
        ordered, frontier = [cwe], [cwe]
        while frontier:
            step = sorted({p for c in frontier for p in self.parents.get(c, [])} - set(ordered))
            ordered.extend(step)
            frontier = step
        return tuple(ordered)

    def family(self, cwe: str) -> str:
        """Top-level (pillar) weakness of the research view."""
        return self.ancestors(cwe)[-1]

    def _technique(self, cwe: str) -> str | None:
        """CWE -> CAPEC -> ATT&CK; the technique supported by most attack patterns wins.

        When no attack pattern of the CWE maps to ATT&CK, the nearest ancestor that has
        a mapping is used. Ties are resolved by technique identifier.
        """
        for candidate in self.ancestors(cwe):
            counts = self.by_cwe.get(candidate)
            if counts:
                return min(counts, key=lambda t: (-counts[t], t))
        return None

    def control_class(self, cwe: str, vendor_fix: bool) -> dict:
        """Weakness class of `configs/control_taxonomy.yaml`; the first match applies."""
        lineage = set(self.ancestors(cwe))
        for entry in self.classes:
            if entry.get("requires_vendor_fix"):
                if vendor_fix:
                    return entry
            elif "roots" not in entry or lineage & set(entry["roots"]):
                return entry
        raise ValueError("control_taxonomy.yaml needs a final class without roots")
