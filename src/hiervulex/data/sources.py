"""Readers for the public vulnerability intelligence sources (Section 5.1)."""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Iterator

from .records import AffectedProduct
from .storage import open_text

_CVE = re.compile(r"CVE-\d{4}-\d{4,}")
_CPE_SEPARATOR = re.compile(r"(?<!\\):")


# -- National Vulnerability Database -----------------------------------------------

def nvd_files(directory: Path, year: int) -> list[Path]:
    """Files of one disclosure year, e.g. nvdcve-2.0-2021.json.gz."""
    files = sorted(p for p in directory.iterdir()
                   if re.search(rf"(?<!\d){year}(?!\d)", p.name)
                   and re.search(r"\.json(\.gz|\.xz|\.zip)?$", p.name))
    if not files:
        raise FileNotFoundError(f"no NVD JSON file for {year} in {directory}")
    return files


def iter_nvd(path: Path) -> Iterator[dict]:
    """Yield the CVE objects of an NVD JSON 2.0 feed, API response or yearly mirror file."""
    with open_text(path) as handle:
        content = json.load(handle)
    if "vulnerabilities" in content:
        for item in content["vulnerabilities"]:
            yield item["cve"]
    elif "cve_items" in content:
        yield from content["cve_items"]
    else:
        raise ValueError(f"{path} is not an NVD JSON 2.0 file")


def english_description(cve: dict) -> str:
    return next((d["value"] for d in cve.get("descriptions", []) if d["lang"] == "en"), "").strip()


def cvss_metric(cve: dict, version: str) -> tuple[float | None, str | None]:
    """Base score and vector of the requested CVSS version, preferring the NVD assessment."""
    metrics = cve.get("metrics", {}).get("cvssMetricV" + version.replace(".", ""), [])
    if not metrics:
        return None, None
    best = min(metrics, key=lambda m: (m.get("source") != "nvd@nist.gov", m.get("type") != "Primary"))
    data = best["cvssData"]
    return float(data["baseScore"]), data["vectorString"]


def primary_cwe(cve: dict, placeholders: set[str]) -> str | None:
    """First specific weakness, preferring the primary (NVD) assignment."""
    entries = sorted(cve.get("weaknesses", []), key=lambda w: w.get("type") != "Primary")
    for entry in entries:
        for description in entry.get("description", []):
            value = description["value"]
            if value.startswith("CWE-") and value not in placeholders:
                return value
    return None


def normalise_name(value: str) -> str:
    """Vendor and product form shared by CPE names and asset inventories."""
    value = value.replace("\\", "").strip().lower()
    return re.sub(r"[\s_\-]+", "_", value).strip("_")


def affected_products(cve: dict) -> list[AffectedProduct]:
    found: dict[AffectedProduct, None] = {}
    for configuration in cve.get("configurations", []):
        for node in configuration.get("nodes", []):
            for match in node.get("cpeMatch", []):
                if not match.get("vulnerable"):
                    continue
                parts = _CPE_SEPARATOR.split(match["criteria"])
                if len(parts) < 6:
                    continue
                found[AffectedProduct(
                    vendor=normalise_name(parts[3]), product=normalise_name(parts[4]),
                    version=parts[5].replace("\\", ""),
                    start_including=match.get("versionStartIncluding"),
                    start_excluding=match.get("versionStartExcluding"),
                    end_including=match.get("versionEndIncluding"),
                    end_excluding=match.get("versionEndExcluding"))] = None
    return list(found)


def has_vendor_fix(cve: dict) -> bool:
    return any("Patch" in (reference.get("tags") or []) for reference in cve.get("references", []))


# -- EPSS, KEV, Exploit Database -----------------------------------------------------

def read_epss(path: Path) -> tuple[dict[str, float], dict[str, str]]:
    """Scores by CVE and the model version and date declared in the file header."""
    metadata: dict[str, str] = {}
    with open_text(path) as handle:
        first = handle.readline()
        if first.startswith("#"):
            for item in first.lstrip("#").strip().split(","):
                name, _, value = item.partition(":")
                metadata[name.strip()] = value.strip()
            header = handle.readline()
        else:
            header = first
        reader = csv.DictReader(handle, fieldnames=header.strip().split(","))
        scores = {row["cve"]: float(row["epss"]) for row in reader}
    if not scores:
        raise ValueError(f"{path} contains no EPSS scores")
    return scores, metadata


def read_kev(path: Path, as_of: str | None = None) -> tuple[dict[str, str], str]:
    """Date of addition by CVE and the catalogue version, restricted to entries up to `as_of`."""
    with open_text(path) as handle:
        content = json.load(handle)
    limit = date.fromisoformat(str(as_of)) if as_of else None
    entries = {v["cveID"]: v["dateAdded"] for v in content["vulnerabilities"]
               if limit is None or date.fromisoformat(v["dateAdded"]) <= limit}
    return entries, content.get("catalogVersion", "")


def read_exploitdb(path: Path) -> set[str]:
    """CVEs referenced by at least one Exploit Database entry (p = 1)."""
    found: set[str] = set()
    with open_text(path) as handle:
        for row in csv.DictReader(handle):
            found.update(_CVE.findall(row.get("codes") or ""))
    return found


# -- CWE, CAPEC, ATT&CK ------------------------------------------------------------

def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def read_cwe_parents(path: Path, view: str = "1000") -> tuple[dict[str, list[str]], dict[str, str]]:
    """ChildOf relations of the research view, and the name of every weakness."""
    import xml.etree.ElementTree as ElementTree
    parents: dict[str, list[str]] = defaultdict(list)
    names: dict[str, str] = {}
    with open_text(path) as handle:
        for _, element in ElementTree.iterparse(handle):
            if _local(element.tag) != "Weakness":
                continue
            identifier = f"CWE-{element.get('ID')}"
            names[identifier] = element.get("Name", "")
            for related in element.iter():
                if (_local(related.tag) == "Related_Weakness" and related.get("Nature") == "ChildOf"
                        and related.get("View_ID") == view):
                    parent = f"CWE-{related.get('CWE_ID')}"
                    if parent not in parents[identifier]:
                        parents[identifier].append(parent)
            element.clear()
    if not names:
        raise ValueError(f"{path} contains no CWE weaknesses")
    return dict(parents), names


def read_capec(path: Path) -> dict[str, tuple[set[str], set[str]]]:
    """Related CWE identifiers and ATT&CK techniques of every attack pattern."""
    if path.name.lower().endswith(".json"):
        return _capec_from_stix(path)
    import xml.etree.ElementTree as ElementTree
    patterns: dict[str, tuple[set[str], set[str]]] = {}
    with open_text(path) as handle:
        for _, element in ElementTree.iterparse(handle):
            if _local(element.tag) != "Attack_Pattern":
                continue
            if element.get("Status") != "Deprecated":
                weaknesses, techniques = set(), set()
                for child in element.iter():
                    if _local(child.tag) == "Related_Weakness" and child.get("CWE_ID"):
                        weaknesses.add(f"CWE-{child.get('CWE_ID')}")
                    elif (_local(child.tag) == "Taxonomy_Mapping"
                          and child.get("Taxonomy_Name") == "ATTACK"):
                        for entry in child:
                            if _local(entry.tag) == "Entry_ID" and entry.text:
                                techniques.add("T" + entry.text.strip().lstrip("T"))
                patterns[f"CAPEC-{element.get('ID')}"] = weaknesses, techniques
            element.clear()
    if not patterns:
        raise ValueError(f"{path} contains no CAPEC attack patterns")
    return patterns


def _capec_from_stix(path: Path) -> dict[str, tuple[set[str], set[str]]]:
    with open_text(path) as handle:
        bundle = json.load(handle)
    patterns: dict[str, tuple[set[str], set[str]]] = {}
    for item in bundle["objects"]:
        if item.get("type") != "attack-pattern" or item.get("x_capec_status") == "Deprecated":
            continue
        identifier, weaknesses, techniques = None, set(), set()
        for reference in item.get("external_references", []):
            source, value = reference.get("source_name", "").lower(), reference.get("external_id")
            if source == "capec":
                identifier = value
            elif source == "cwe":
                weaknesses.add(value)
            elif source == "attack":
                techniques.add(value)
        if identifier:
            patterns[identifier] = weaknesses, techniques
    if not patterns:
        raise ValueError(f"{path} contains no CAPEC attack patterns")
    return patterns


def read_attack_techniques(path: Path) -> dict[str, str]:
    """Names of the ATT&CK techniques that are neither revoked nor deprecated."""
    with open_text(path) as handle:
        bundle = json.load(handle)
    techniques = {}
    for item in bundle["objects"]:
        if (item.get("type") != "attack-pattern" or item.get("revoked")
                or item.get("x_mitre_deprecated")):
            continue
        for reference in item.get("external_references", []):
            if reference.get("source_name") == "mitre-attack":
                techniques[reference["external_id"]] = item["name"]
    if not techniques:
        raise ValueError(f"{path} contains no ATT&CK techniques")
    return techniques
