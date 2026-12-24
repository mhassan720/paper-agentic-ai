"""Persistent store of completions and attention weights.

The bandit, integrity and reward analyses replay stored agent outputs (Section 6.4.4), so
each distinct prompt is decoded once per model and adapter. The scalability experiment
measures time and bypasses the store.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Sequence

from .backends import Completion, ModelSpec
from .prompts import Prompt


def keys(spec: ModelSpec, prompts: Sequence[Prompt], kind: str = "completion") -> list[str]:
    identity = spec.fingerprint               # reads the adapter once per call
    return [hashlib.sha256(json.dumps([kind, identity, p.system, p.user, p.prefix]).encode()).hexdigest()
            for p in prompts]


class Store:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.execute("CREATE TABLE IF NOT EXISTS entries (key TEXT PRIMARY KEY, value TEXT)")

    def get(self, keys: Sequence[str]) -> dict[str, dict]:
        found = {}
        for start in range(0, len(keys), 500):
            block = keys[start:start + 500]
            marks = ",".join("?" * len(block))
            for k, v in self.connection.execute(f"SELECT key, value FROM entries WHERE key IN ({marks})", block):
                found[k] = json.loads(v)
        return found

    def put(self, items: dict[str, dict]) -> None:
        with self.connection:
            self.connection.executemany("INSERT OR REPLACE INTO entries VALUES (?, ?)",
                                        [(k, json.dumps(v)) for k, v in items.items()])

    def close(self) -> None:
        self.connection.close()


class CachedGenerator:
    """Decodes the prompts that the store does not hold, in blocks that survive an interruption."""

    def __init__(self, backend, store: Store | None, block: int = 2048) -> None:
        self.backend, self.store, self.block = backend, store, block

    def generate(self, spec: ModelSpec, prompts: Sequence[Prompt]) -> list[Completion]:
        if self.store is None:
            return self.backend.generate(spec, prompts)
        wanted = keys(spec, prompts)
        known = self.store.get(list(dict.fromkeys(wanted)))
        pending = {k: p for k, p in zip(wanted, prompts) if k not in known}
        names = list(pending)
        for start in range(0, len(names), self.block):
            block = names[start:start + self.block]
            fresh = self.backend.generate(spec, [pending[k] for k in block])
            entries = {k: {"text": c.text, "tokens": c.tokens} for k, c in zip(block, fresh)}
            self.store.put(entries)
            known.update(entries)
        return [Completion(**known[k]) for k in wanted]

