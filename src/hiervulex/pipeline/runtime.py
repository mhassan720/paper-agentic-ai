"""Shared resources of a run: corpus, environment, inference backend and stored outputs."""

from __future__ import annotations

from functools import cached_property

import numpy as np
import pandas as pd

from ..agents.agent import AgentFactory
from ..agents.backends import make_backend
from ..agents.cache import CachedGenerator, Store
from ..data.corpus import Corpus
from ..data.storage import AuditTrail, read_json
from ..environment.build import Environment
from ..explain.attention import AttentionReader
from .assessment import Assessor


class Runtime:
    """One model occupies the device at a time: the serving engine and the model that reads
    attention release each other before loading, as in the single-device setting of the paper."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.corpus, self.environment = Corpus(cfg), Environment(cfg)
        self.store = Store(cfg.work("cache", "outputs.sqlite"))
        self.backend = make_backend(cfg.params)
        self.reader = AttentionReader(cfg.params, self.store)
        self.backend.before_load, self.reader.before_load = self.reader.close, self.backend.close
        self.factory = AgentFactory(cfg, CachedGenerator(self.backend, self.store))
        self.audit = AuditTrail(cfg.work("audit.jsonl"))

    @cached_property
    def records(self) -> dict:
        return {**self.corpus.records, **self.corpus.later}

    def assessor(self, variant: str | None = None, model: str | None = None, tuned: bool = True,
                 attention: bool = True) -> Assessor:
        return Assessor(self.cfg, self.records, self.factory.vulnerability(variant, model, tuned),
                        self.factory.contextual(variant, model, tuned), self.reader if attention else None)

    def assessed(self, *splits: str, **options) -> pd.DataFrame:
        """Pairs of the given splits with stored or freshly computed agent outputs."""
        return self.assessor(**options).assess(self.environment.split(*splits))

    def assess_many(self, frames: list[pd.DataFrame], **options) -> list[pd.DataFrame]:
        """Assess several tables in one pass, which avoids reloading models between them."""
        if not frames:
            return []
        assessed = self.assessor(**options).assess(pd.concat(frames, ignore_index=True))
        edges = np.cumsum([0, *map(len, frames)])
        return [assessed.iloc[a:b].reset_index(drop=True) for a, b in zip(edges[:-1], edges[1:])]

    def urgency(self, cve_ids, **options) -> pd.Series:
        """r-hat of single vulnerabilities, including those without an affected asset."""
        from ..data.features import record_table
        records = [self.records[c] for c in cve_ids]
        assessor = self.assessor(attention=False, **options)
        outputs = assessor.urgency(record_table(records))
        return pd.Series([o.values["risk_score"] for o in outputs], index=list(cve_ids), name="r_hat")

    def snapshot(self) -> str:
        """Short identity of the data snapshot, recorded with every decision."""
        import hashlib
        import json
        content = read_json(self.cfg.work("corpus", "snapshot.json"), "hiervulex prepare")
        return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()[:16]

    def close(self) -> None:
        self.backend.close()
        self.reader.close()
        self.store.close()
