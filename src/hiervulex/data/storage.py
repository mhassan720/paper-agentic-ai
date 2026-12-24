"""Small helpers for the files kept in the work directory."""

from __future__ import annotations

import gzip
import hashlib
import json
import pickle
import lzma
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import IO, Any, Iterable, Iterator

import numpy as np


def open_text(path: Path) -> IO[str]:
    """Open a plain, gzip, xz or single-member zip file as text."""
    name = path.name.lower()
    if name.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    if name.endswith(".xz"):
        return lzma.open(path, "rt", encoding="utf-8")
    if name.endswith(".zip"):
        import io
        archive = zipfile.ZipFile(path)
        members = [m for m in archive.namelist() if not m.endswith("/")]
        if len(members) != 1:
            raise ValueError(f"{path} must contain exactly one file, found {len(members)}")
        return io.TextIOWrapper(archive.open(members[0]), encoding="utf-8")
    return open(path, encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def source_digest() -> str:
    """Hash of the package source, so that stored intermediate results do not outlive a code change."""
    digest = hashlib.sha256()
    for file in sorted(Path(__file__).resolve().parents[1].rglob("*.py")):
        digest.update(file.read_bytes())
    return digest.hexdigest()


def _plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot serialise {type(value)}")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=_plain) + "\n", encoding="utf-8")


def read_json(path: Path, produced_by: str) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist; run `{produced_by}` first")
    return json.loads(path.read_text(encoding="utf-8"))


def write_state(path: Path, value: Any) -> None:
    """Pickle `value`; the file appears complete or not at all."""
    partial = path.with_name(path.name + ".partial")
    with open(partial, "wb") as handle:
        pickle.dump(value, handle)
    partial.replace(path)


def read_state(path: Path) -> Any:
    """Only for files under work_dir that :func:`write_state` produced."""
    with open(path, "rb") as handle:
        return pickle.load(handle)


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, default=_plain) + "\n")
            count += 1
    return count


def read_jsonl(path: Path, produced_by: str) -> Iterator[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist; run `{produced_by}` first")
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


class AuditTrail:
    """Append-only JSON-lines log of source updates, rewards, updates and retraining events."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path

    def write(self, event: str, **details: Any) -> None:
        from datetime import datetime, timezone
        entry = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": event}
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({**entry, **details}, default=_plain) + "\n")
