"""Pooled attention weights of the Contextual Awareness Agent (Equation 6, Section 3.7)."""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np

from ..agents.agent import Agent, AgentOutput
from ..agents.backends import ModelSpec, chat_text, load_model, release_memory
from ..agents.cache import Store, keys
from ..agents.prompts import Prompt


class AttentionReader:
    """Reads decoder attention with a forward pass; the serving engine does not expose it."""

    def __init__(self, params, store: Store | None) -> None:
        self.params, self.store = params, store
        self.loaded: ModelSpec | None = None
        self.model = self.tokenizer = None
        self.before_load = lambda: None

    def _load(self, spec: ModelSpec) -> None:
        if self.loaded != spec:
            self.close()
            self.before_load()
            self.model, self.tokenizer = load_model(spec, self.params.inference.dtype,
                                                    attn_implementation="eager")
            self.loaded = spec

    def close(self) -> None:
        if self.model is not None:
            self.model = self.tokenizer = self.loaded = None
            release_memory()

    def weights(self, agent: Agent, prompts: Sequence[Prompt], outputs: Sequence[AgentOutput],
                score: str = "exposure_score") -> np.ndarray:
        """Field weights, normalised to sum to one, one row per assessment."""
        fields = self.params.explain.attention.fields
        fields = [f for f in fields if f in agent.template.fields]
        continued = [Prompt(p.system, p.user, p.spans, _until_score(o.text, score))
                     for p, o in zip(prompts, outputs)]
        names = keys(agent.spec, continued, "attention:" + ",".join(fields))
        known = self.store.get(list(dict.fromkeys(names))) if self.store else {}
        pending = {k: p for k, p in zip(names, continued) if k not in known}
        order, size = list(pending), self.params.inference.attention_batch_size
        for start in range(0, len(order), size):
            block = order[start:start + size]
            self._load(agent.spec)
            values = self._forward([pending[k] for k in block], fields)
            fresh = {k: {"weights": v.tolist()} for k, v in zip(block, values)}
            if self.store:
                self.store.put(fresh)
            known.update(fresh)
        return np.array([known[k]["weights"] for k in names]).reshape(len(names), len(fields))

    def _forward(self, prompts: list[Prompt], fields: list[str]) -> np.ndarray:
        import torch
        rows, spans = [], []
        for prompt in prompts:
            text = chat_text(self.tokenizer, prompt)
            offset = text.index(prompt.user)
            encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            rows.append(encoded["input_ids"])
            spans.append([[i for i, (a, b) in enumerate(encoded["offset_mapping"])
                           if a < prompt.spans[f][1] + offset and b > prompt.spans[f][0] + offset and b > a]
                          for f in fields])
        batch = self.tokenizer.pad({"input_ids": rows}, padding=True, padding_side="left",
                                   return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            attention = self.model(**batch, output_attentions=True, use_cache=False).attentions
        layers = self.params.explain.attention.layers
        # last position: the token from which the exposure score is generated
        final = torch.stack([a[:, :, -1, :].float() for a in attention[-layers:]])   # layer, row, head, token
        width = batch["input_ids"].shape[1]
        result = np.zeros((len(prompts), len(fields)))
        for r, (ids, positions) in enumerate(zip(rows, spans)):
            shift = width - len(ids)
            for f, tokens in enumerate(positions):
                mass = final[:, r][:, :, [shift + t for t in tokens]].mean(dim=-1)   # layer, head
                result[r, f] = float(mass.max(dim=1).values.mean())
        return result / result.sum(axis=1, keepdims=True)


def _until_score(text: str, score: str) -> str:
    """The completion up to the first character of the score value."""
    match = re.search(rf'"{score}"\s*:\s*', text)
    return text[:match.end()] if match else "{" + f'"{score}": '
