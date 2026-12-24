"""Baselines built on language models: RAG-LLM, Single-Agent and Flat Multi-Agent (Section 6.2.5)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..agents.prompts import contextual_values, load_template, vulnerability_values
from ..agents.agent import Agent
from ..agents.backends import ModelSpec
from ..agents.parsing import VULNERABILITY
from ..data.records import VulnerabilityRecord


class RAGLLM:
    """A single Llama 3.1 8B Instruct model with the top-k similar records in its prompt."""

    name = "RAG-LLM"

    def __init__(self, runtime) -> None:
        self.runtime, self.cfg = runtime, runtime.cfg
        self.top_k = self.cfg.params.baselines.rag.top_k
        self.index_file = self.cfg.work("cache", "rag_index.npz")

    def _text(self, record: VulnerabilityRecord, technique_name: str) -> str:
        """An indexed NVD, EPSS and ATT&CK record. The exploitation label is never included."""
        technique = f"{record.technique} {technique_name}".strip() if record.technique else "none"
        description = record.description[:self.cfg.params.baselines.rag.description_characters]
        return (f"{record.cve_id}: {description} CVSS {record.cvss:.1f}; EPSS {record.epss:.5f}; "
                f"{record.cwe}; ATT&CK {technique}")

    def fit(self, records=None) -> "RAGLLM":
        from sentence_transformers import SentenceTransformer
        from ..data.sources import read_attack_techniques
        self.runtime.backend.close()
        self.runtime.reader.close()
        names = read_attack_techniques(self.cfg.path("raw.attack_stix"))
        # records under evaluation are not part of the index
        held_out = {r.cve_id for r in self.runtime.corpus.split("evaluation", "calibration")}
        self.documents = [r for c, r in sorted(self.runtime.corpus.records.items()) if c not in held_out]
        self.texts = [self._text(r, names.get(r.technique, "")) for r in self.documents]
        self.names = names
        self.encoder = SentenceTransformer(self.cfg.model("embedding"))
        if self.index_file.is_file():
            stored = np.load(self.index_file)
            if stored["identity"].item() == self._identity():
                self.index = stored["vectors"]
                return self
        self.index = self.encoder.encode(self.texts, normalize_embeddings=True, batch_size=256).astype(np.float32)
        np.savez(self.index_file, vectors=self.index, identity=self._identity())
        return self

    def _identity(self) -> str:
        import hashlib
        digest = hashlib.sha256(self.cfg.model("embedding").encode())
        for text in self.texts:
            digest.update(text.encode())
        return digest.hexdigest()

    def score(self, records: list[VulnerabilityRecord]) -> np.ndarray:
        queries = self.encoder.encode([self._text(r, self.names.get(r.technique, "")) for r in records],
                                      normalize_embeddings=True, batch_size=256).astype(np.float32)
        nearest = []
        for start in range(0, len(queries), 512):
            similarity = queries[start:start + 512] @ self.index.T
            nearest.append(np.argsort(-similarity, axis=1, kind="stable")[:, :self.top_k])
        params = self.cfg.params
        adapter = (self.runtime.factory.adapter(params.agents.task_model, "vulnerability_agent", "original")
                   if params.baselines.rag.fine_tuned else None)
        agent = Agent("rag_llm", load_template(self.cfg, "rag", "rag_llm"),
                      ModelSpec(self.cfg.model(params.agents.task_model), adapter), VULNERABILITY,
                      self.runtime.factory.generator, params, self.runtime.factory.statistics)
        values = [{**vulnerability_values(record, params.agents),
                   "retrieved": "\n".join(f"  - {self.texts[i]}" for i in row)}
                  for record, row in zip(records, np.concatenate(nearest))]
        return np.array([o.values["risk_score"] for o in agent.run(values)])


def single_agent_outputs(runtime, pairs: pd.DataFrame, model: str | None = None, tuned: bool = True
                         ) -> tuple[np.ndarray, np.ndarray]:
    agent = runtime.factory.single(model, tuned)
    params = runtime.cfg.params.agents
    values = [{**contextual_values(pair, None, params), **vulnerability_values(runtime.records[pair["cve_id"]], params)}
              for pair in pairs.to_dict("records")]
    outputs = agent.run(values)
    return (np.array([o.values["risk_score"] for o in outputs]),
            np.array([o.values["exposure_score"] for o in outputs]))


def single_agent_urgency(runtime, cve_ids: list[str], model: str | None = None) -> pd.Series:
    """Risk score of the Single-Agent for vulnerabilities without an affected asset."""
    agent, params = runtime.factory.single(model), runtime.cfg.params.agents
    unknown = dict.fromkeys(agent.template.fields, params.mask_token)
    values = [{**unknown, **vulnerability_values(runtime.records[c], params)} for c in cve_ids]
    return pd.Series([o.values["risk_score"] for o in agent.run(values)], index=cve_ids, dtype=float)


def average_pairs(pairs: pd.DataFrame, risk: np.ndarray, exposure: np.ndarray) -> pd.DataFrame:
    """Unweighted mean of the two assessments, without verification."""
    return pd.DataFrame({"cve_id": pairs.cve_id.to_numpy(), "pair_id": pairs.pair_id.to_numpy(),
                         "joint_risk": 0.5 * (np.asarray(risk) + np.asarray(exposure))})
