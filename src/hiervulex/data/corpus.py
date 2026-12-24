"""Corpus construction, exploitation labels and splits (Section 6.2.1)."""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import RAW
from . import sources
from .records import VulnerabilityRecord
from .storage import AuditTrail, read_json, read_jsonl, sha256, write_json, write_jsonl
from .validation import OutlierFilter, missing_fields
from .weaknesses import WeaknessCatalogue

log = logging.getLogger(__name__)
PREPARE = "hiervulex prepare"


def _parse_file(job: tuple[Path, tuple[int, ...], str, tuple[str, ...]]) -> list[dict]:
    path, years, cvss_version, placeholders = job
    rows = []
    for cve in sources.iter_nvd(path):
        year = int(cve["published"][:4])
        if cve.get("vulnStatus") == "Rejected" or year not in years:
            continue
        cvss, vector = sources.cvss_metric(cve, cvss_version)
        rows.append(dict(
            cve_id=cve["id"], published=cve["published"][:10], year=year,
            description=sources.english_description(cve), cvss=cvss, cvss_vector=vector,
            cwe=sources.primary_cwe(cve, set(placeholders)),
            affected=sources.affected_products(cve), vendor_fix=sources.has_vendor_fix(cve)))
    return rows


@dataclass
class Intelligence:
    """The versioned snapshots that Phase 1 joins on the CVE identifier."""

    epss: dict[str, float]
    epss_metadata: dict[str, str]
    kev: dict[str, str]
    kev_version: str
    exploits: set[str]
    catalogue: WeaknessCatalogue

    @classmethod
    def load(cls, cfg, epss_key: str, kev_as_of: str | None) -> "Intelligence":
        epss, metadata = sources.read_epss(cfg.path(epss_key))
        kev, version = sources.read_kev(cfg.path("raw.kev_json"), kev_as_of)
        return cls(epss, metadata, kev, version,
                   sources.read_exploitdb(cfg.path("raw.exploitdb_csv")), WeaknessCatalogue.load(cfg))


def collect(cfg, years: list[int], file_years: list[int], intel: Intelligence
            ) -> tuple[list[VulnerabilityRecord], Counter]:
    """Schema, value and technique normalisation, followed by the completeness check.

    `years` are disclosure years and `file_years` the NVD files that are read: a CVE can be
    published in a later year than the one in its identifier, by which NVD groups its files.
    """
    c = cfg.params.corpus
    directory = cfg.path("raw.nvd_dir")
    jobs = [(path, tuple(years), c.cvss_version, tuple(c.placeholder_cwe))
            for year in file_years for path in sources.nvd_files(directory, year)]
    records, dropped, seen = [], Counter(), set()
    with ProcessPoolExecutor(max_workers=cfg.params.n_jobs) as pool:
        for rows in pool.map(_parse_file, jobs):
            for row in rows:
                if row["cve_id"] in seen:
                    continue
                seen.add(row["cve_id"])
                record = VulnerabilityRecord(
                    **row, epss=intel.epss.get(row["cve_id"]), poc=row["cve_id"] in intel.exploits,
                    technique=intel.catalogue.technique(row["cwe"]) if row["cwe"] else None,
                    kev=row["cve_id"] in intel.kev, kev_date=intel.kev.get(row["cve_id"]))
                missing = missing_fields(record)
                if missing:
                    dropped.update(missing)
                    dropped["records"] += 1
                else:
                    records.append(record)
    records.sort(key=lambda r: r.cve_id)
    return records, dropped


def matched_negatives(positives: list[VulnerabilityRecord], pool: list[VulnerabilityRecord],
                      ratio: float, match_on: list[str], catalogue: WeaknessCatalogue,
                      rng: np.random.Generator) -> list[VulnerabilityRecord]:
    """Sample `ratio` negatives per positive, matched on year, CWE family and vendor.

    The match is exact where the pool allows it. Remaining slots of a positive are filled
    after relaxing the criteria one at a time, starting from the last entry of `match_on`.
    """
    def attributes(record: VulnerabilityRecord) -> dict:
        return {"year": record.year, "cwe_family": catalogue.family(record.cwe),
                "vendor": record.affected[0].vendor}

    levels = [match_on[:n] for n in range(len(match_on), -1, -1)]
    described = [attributes(r) for r in pool]
    order = rng.permutation(len(pool))
    strata: list[dict[tuple, list[int]]] = []
    for level in levels:
        index: dict[tuple, list[int]] = defaultdict(list)
        for i in order:
            index[tuple(described[i][k] for k in level)].append(int(i))
        strata.append(index)

    target = int(round(ratio * len(positives)))
    if target > len(pool):
        raise ValueError(f"{target} negatives requested, the pool holds {len(pool)}")
    quota = np.full(len(positives), target // max(len(positives), 1))
    quota[rng.permutation(len(positives))[: target - quota.sum()]] += 1
    wanted = [attributes(p) for p in positives]
    taken: set[int] = set()
    for level, index in zip(levels, strata):
        for slot, need in enumerate(wanted):
            candidates = index.get(tuple(need[k] for k in level), [])
            while quota[slot] and candidates:
                choice = candidates.pop()
                if choice not in taken:
                    taken.add(choice)
                    quota[slot] -= 1
    return [pool[i] for i in sorted(taken)]


def stratified_split(labels: np.ndarray, fraction: float, rng: np.random.Generator) -> np.ndarray:
    """Boolean mask that selects `fraction` of the rows, keeping the class proportions."""
    size = int(round(fraction * len(labels)))
    positives, negatives = np.flatnonzero(labels), np.flatnonzero(~labels.astype(bool))
    take_positive = int(round(fraction * len(positives)))
    mask = np.zeros(len(labels), dtype=bool)
    mask[rng.permutation(positives)[:take_positive]] = True
    mask[rng.permutation(negatives)[: size - take_positive]] = True
    return mask


def prepare(cfg) -> dict:
    """Phase 1 for the vulnerability side. Writes the corpus, the labelled set and a summary."""
    cfg.require(RAW)
    c = cfg.params.corpus
    rng = np.random.default_rng(cfg.params.base_seed)
    intel = Intelligence.load(cfg, "raw.epss_csv", c.kev_as_of)
    window = list(range(c.first_year, c.last_year + 1))
    records, dropped = collect(cfg, window, window, intel)

    outliers = OutlierFilter(c.outlier_z).fit(records)
    for record, flag in zip(records, outliers.flags(records)):
        record.outlier = bool(flag)
    if c.outlier_action == "drop":
        records = [r for r in records if not r.outlier]

    positives = [r for r in records if r.kev]
    uncertain = [r for r in records if not r.kev and r.epss >= c.uncertain_epss_threshold]
    remainder = [r for r in records if not r.kev and r.epss < c.uncertain_epss_threshold]
    if not positives:
        raise ValueError("no record of the corpus is listed in the KEV catalogue")
    negatives = matched_negatives(positives, remainder, c.negatives_per_positive,
                                  c.match_on, intel.catalogue, rng)

    labelled = sorted(positives + negatives, key=lambda r: r.cve_id)
    labels = np.array([r.kev for r in labelled])
    evaluation = stratified_split(labels, c.evaluation_fraction, rng)
    split = np.where(evaluation, "evaluation", "finetune").astype(object)
    training = np.flatnonzero(~evaluation)
    calibration = stratified_split(labels[training], c.calibration_fraction, rng)
    split[training[calibration]] = "calibration"

    # Alternative labellings used by the label-noise analysis; systems are not retrained on them.
    held_out = {r.cve_id for r, s in zip(labelled, split) if s != "evaluation"}
    evaluation_positives = [r for r, s in zip(labelled, split) if s == "evaluation" and r.kev]
    available = [r for r in remainder if r.cve_id not in held_out]
    strict = matched_negatives(evaluation_positives, sorted(available + uncertain, key=lambda r: r.cve_id),
                               c.negatives_per_positive, c.match_on, intel.catalogue, rng)
    widened = matched_negatives(evaluation_positives, available, c.label_sensitivity.widened_ratio,
                                c.match_on, intel.catalogue, rng)

    later, later_dropped = _out_of_time(cfg, rng)

    write_jsonl(cfg.work("corpus", "corpus.jsonl.gz"), (r.to_dict() for r in records))
    write_jsonl(cfg.work("corpus", "out_of_time.jsonl.gz"), (r.to_dict() for r in later))
    pd.DataFrame({"cve_id": [r.cve_id for r in labelled], "label": labels.astype(int), "split": split}
                 ).to_parquet(cfg.work("corpus", "labelled.parquet"), index=False)
    write_json(cfg.work("corpus", "alternative_labels.json"),
               {"uncertain_as_negative": [r.cve_id for r in strict],
                "widened_ratio": [r.cve_id for r in widened]})

    summary = {
        "corpus_records": len(records), "years": [c.first_year, c.last_year],
        "confirmed_exploited": len(positives), "uncertain_held_out": len(uncertain),
        "sampled_negatives": len(negatives), "labelled_set": len(labelled),
        "positive_prevalence": float(labels.mean()),
        "training_split": int((split != "evaluation").sum()),
        "finetune_split": int((split == "finetune").sum()),
        "calibration_split": int((split == "calibration").sum()),
        "evaluation_split": int((split == "evaluation").sum()),
        "unique_cwe": len({r.cwe for r in labelled}),
        "unique_techniques": len({r.technique for r in labelled if r.technique}),
        "distinct_vendors": len({v for r in labelled for v, _ in r.products}),
        "outlier_flags": sum(r.outlier for r in records),
        "out_of_time_records": len(later), "out_of_time_positives": sum(r.kev for r in later),
        "dropped_incomplete": dict(dropped), "out_of_time_dropped": dict(later_dropped),
    }
    write_json(cfg.work("corpus", "summary.json"), summary)
    write_json(cfg.work("corpus", "snapshot.json"), snapshot(cfg, intel))
    AuditTrail(cfg.work("audit.jsonl")).write("corpus_prepared", **summary)
    return summary


def _out_of_time(cfg, rng: np.random.Generator) -> tuple[list[VulnerabilityRecord], Counter]:
    """Vulnerabilities disclosed after the corpus window, labelled at a later date (Section 6.3)."""
    c = cfg.params.corpus
    intel = Intelligence.load(cfg, "raw.epss_out_of_time_csv", c.out_of_time.kev_as_of)
    year = c.out_of_time.year
    records, dropped = collect(cfg, [year], [year - 1, year], intel)
    positives = [r for r in records if r.kev]
    pool = [r for r in records if not r.kev and r.epss < c.uncertain_epss_threshold]
    needed = c.out_of_time.sample_size - len(positives)
    if not positives or needed <= 0:
        raise ValueError(f"cannot draw an out-of-time sample of {c.out_of_time.sample_size} records "
                         f"from {len(positives)} exploited vulnerabilities of {c.out_of_time.year}")
    negatives = matched_negatives(positives, pool, needed / len(positives), c.match_on,
                                  intel.catalogue, rng)
    return sorted(positives + negatives, key=lambda r: r.cve_id), dropped


def snapshot(cfg, intel: Intelligence) -> dict:
    """Identity of every source file, so that an assessment can be traced to its data."""
    files: dict[str, str] = {}
    for key in cfg.paths.raw:
        path = cfg.path(f"raw.{key}")
        for item in sorted(path.iterdir()) if path.is_dir() else [path]:
            if item.is_file():
                files[f"{key}/{item.name}"] = sha256(item)
    return {"files": files, "epss": intel.epss_metadata, "kev_version": intel.kev_version}


class Corpus:
    """Read access to the artefacts written by :func:`prepare`."""

    def __init__(self, cfg) -> None:
        self.records = {d["cve_id"]: VulnerabilityRecord.from_dict(d)
                        for d in read_jsonl(cfg.work("corpus", "corpus.jsonl.gz"), PREPARE)}
        self.later = {d["cve_id"]: VulnerabilityRecord.from_dict(d)
                      for d in read_jsonl(cfg.work("corpus", "out_of_time.jsonl.gz"), PREPARE)}
        self.labelled = pd.read_parquet(cfg.work("corpus", "labelled.parquet"))
        self.alternatives = read_json(cfg.work("corpus", "alternative_labels.json"), PREPARE)
        self.summary = read_json(cfg.work("corpus", "summary.json"), PREPARE)

    def split(self, *names: str) -> list[VulnerabilityRecord]:
        chosen = self.labelled[self.labelled.split.isin(names)].cve_id
        return [self.records[c] for c in chosen]

    def record(self, cve_id: str) -> VulnerabilityRecord:
        return self.records.get(cve_id) or self.later[cve_id]

    def unlabelled(self) -> list[VulnerabilityRecord]:
        known = set(self.labelled.cve_id)
        return [r for c, r in self.records.items() if c not in known]
