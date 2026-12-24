"""Builds and reloads the evaluation environment: assets, pairs and ground truth."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.corpus import Corpus
from ..data.features import FeatureEncoder
from ..data.records import AssetRecord, Zone
from ..data.storage import AuditTrail, read_json, read_jsonl, write_json, write_jsonl
from ..data.weaknesses import WeaknessCatalogue
from .generator import configured_zones, generate_population
from .pairing import build_pairs
from .use_case import UseCase

BUILD = "hiervulex environment"


def build(cfg, with_use_case: bool) -> dict:
    corpus = Corpus(cfg)
    catalogue = WeaknessCatalogue.load(cfg)
    rng = np.random.default_rng([cfg.params.base_seed, 1])
    FeatureEncoder.fit(corpus.split("finetune"), cfg.params.corpus.prior_strength,
                       cfg.params.bandits.epss_quantiles).save(cfg.work("environment", "features.json"))

    assets, rates = generate_population(list(corpus.records.values()), cfg, rng)
    zones = configured_zones(cfg.params.environment)
    split = dict(zip(corpus.labelled.cve_id, corpus.labelled.split))
    labelled = [corpus.records[c] for c in corpus.labelled.cve_id]
    limit = cfg.params.environment.max_assets_per_vulnerability
    pairs = build_pairs(labelled, assets, zones, catalogue, cfg, rates, rng, limit)
    alternatives = sorted(set(corpus.alternatives["uncertain_as_negative"]
                              + corpus.alternatives["widened_ratio"]) - set(split))
    extra = [build_pairs(rows, assets, zones, catalogue, cfg, rates, rng, limit).assign(split=name)
             for name, rows in (("alternative", [corpus.records[c] for c in alternatives]),
                                ("out_of_time", list(corpus.later.values())))]
    pairs["split"] = pairs.cve_id.map(split)

    summary = {"generated_assets": len(assets), "generated_pairs": len(pairs),
               "internet_facing_pairs": int(pairs.ext_reachable.sum()),
               "labelled_without_pair": len(split) - pairs.cve_id.nunique()}
    if with_use_case:
        operator = UseCase.load(cfg)
        overlap = set(zones) & set(operator.zones)
        if overlap:
            raise ValueError(f"segment names collide with generated zones: {sorted(overlap)}")
        own = build_pairs(labelled, operator.assets, operator.zones, catalogue, cfg, None)
        own["split"] = "use_case"
        assets, zones = assets + operator.assets, {**zones, **operator.zones}
        extra.append(own)
        summary["use_case"] = {**operator.summary, "pairs": len(own)}
    everything = pd.concat([pairs, *extra], ignore_index=True)

    write_jsonl(cfg.work("environment", "assets.jsonl.gz"), (a.to_dict() for a in assets))
    write_json(cfg.work("environment", "zones.json"),
               [{"name": z.name, "reach": z.reach, "external": z.external, "adjacent": list(z.adjacent)}
                for z in zones.values()])
    write_json(cfg.work("environment", "disruption_rates.json"),
               [[vendor, product, rate] for (vendor, product), rate in rates.items()])
    everything.to_parquet(cfg.work("environment", "pairs.parquet"), index=False)
    write_json(cfg.work("environment", "summary.json"), summary)
    AuditTrail(cfg.work("audit.jsonl")).write("environment_built", **summary)
    return summary


class Environment:
    """Read access to the artefacts written by :func:`build`."""

    def __init__(self, cfg) -> None:
        self.assets = {d["asset_id"]: AssetRecord.from_dict(d)
                       for d in read_jsonl(cfg.work("environment", "assets.jsonl.gz"), BUILD)}
        self.zones = {z["name"]: Zone(z["name"], z["reach"], z["external"], tuple(z["adjacent"]))
                      for z in read_json(cfg.work("environment", "zones.json"), BUILD)}
        generated = set(cfg.params.environment.zones)
        self.topology = {"generated": {n: z for n, z in self.zones.items() if n in generated},
                         "use_case": {n: z for n, z in self.zones.items() if n not in generated}}
        self.pairs = pd.read_parquet(cfg.work("environment", "pairs.parquet"))
        self.summary = read_json(cfg.work("environment", "summary.json"), BUILD)
        self.rates = {(v, p): r for v, p, r in
                      read_json(cfg.work("environment", "disruption_rates.json"), BUILD)}
        self.encoder = FeatureEncoder.load(cfg.work("environment", "features.json"))

    def split(self, *names: str) -> pd.DataFrame:
        frame = self.pairs[self.pairs.split.isin(names)].reset_index(drop=True)
        if frame.empty and "use_case" in names:
            raise ValueError("the environment was built without the use case; set the use_case paths "
                             "and run `hiervulex environment --use-case`")
        return frame
