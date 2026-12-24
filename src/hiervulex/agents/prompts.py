"""Prompt rendering (Listings 1 to 3) with the character span of every field.

The spans are what makes the pooled attention of Section 3.7 well defined, and the same
rendering is used for fine-tuning, inference and the deletion tests.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from ..data.features import UNMAPPED
from ..data.records import VulnerabilityRecord

_PLACEHOLDER = re.compile(r"\{([A-Za-z_]+)\}")

# prompt field -> field of the numeric encodings in data/features.py
VA_PROMPT_FIELDS = {"cvss": "cvss", "e": "epss", "p": "poc", "cwe": "cwe", "t": "technique",
                    "S_aff": "affected"}


@dataclass
class Prompt:
    system: str
    user: str
    spans: dict[str, tuple[int, int]] = field(default_factory=dict)  # field -> span in `user`
    prefix: str = ""                                                 # forced start of the answer


class PromptTemplate:
    """A template file: a SYSTEM paragraph followed by the user message."""

    def __init__(self, path: Path) -> None:
        text = path.read_text(encoding="utf-8").strip()
        system, separator, body = text.partition("\n\n")
        if not system.startswith("SYSTEM:") or not separator:
            raise ValueError(f"{path} must start with a SYSTEM paragraph")
        self.system = " ".join(system.removeprefix("SYSTEM:").split())
        self.body = body
        self.fields = _PLACEHOLDER.findall(body)

    def render(self, values: Mapping[str, str], prefix: str = "") -> Prompt:
        missing = [f for f in self.fields if f not in values]
        if missing:
            raise KeyError(f"no value for prompt fields {missing}")
        parts, spans, cursor, length = [], {}, 0, 0
        for match in _PLACEHOLDER.finditer(self.body):
            literal, value = self.body[cursor:match.start()], str(values[match.group(1)])
            parts += [literal, value]
            start = length + len(literal)
            length = start + len(value)
            spans[match.group(1)] = (start, length)
            cursor = match.end()
        parts.append(self.body[cursor:])
        return Prompt(self.system, "".join(parts), spans, prefix)


def load_template(cfg, variant: str, agent: str) -> PromptTemplate:
    path = cfg.prompts_dir / variant / f"{agent}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"no prompt '{agent}' in variant '{variant}' ({path})")
    return PromptTemplate(path)


def number(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}"


def describe_affected(record: VulnerabilityRecord, limit: int) -> str:
    """S_aff as text: every product once, with the constraint of its first entry."""
    first: dict[tuple[str, str], str] = {}
    for a in record.affected:
        if a.key in first:
            continue
        low = (f">={a.start_including}" if a.start_including else f">{a.start_excluding}" if a.start_excluding else "")
        high = (f"<={a.end_including}" if a.end_including else f"<{a.end_excluding}" if a.end_excluding else "")
        constraint = " ".join(filter(None, (low, high))) or (a.version if a.version not in "*-" else "all versions")
        first[a.key] = f"{a.vendor} {a.product} ({constraint})"
    shown = list(first.values())[:limit]
    more = len(first) - len(shown)
    return "; ".join(shown) + (f"; and {more} more" if more else "")


def vulnerability_values(record: VulnerabilityRecord, agents) -> dict[str, str]:
    return {
        "cve_id": record.cve_id, "cvss": number(record.cvss, 1), "e": number(record.epss, 5),
        "p": "yes" if record.poc else "no", "cwe": record.cwe, "t": record.technique or UNMAPPED,
        "S_aff": describe_affected(record, agents.max_affected_products),
        "description": record.description,
    }


def contextual_values(pair: Mapping[str, Any], r_hat: float | None, agents) -> dict[str, str]:
    """Fields of Listing 2 for one row of the pair table."""
    recency = pair["patch_recency"]
    last = "no recorded patch" if recency != recency else f"last patch {int(recency)} days ago"
    values = {
        "cve_id": pair["cve_id"], "asset_id": pair["asset_id"], "zone": pair["zone"],
        "adj_zones": str(int(pair["n_adjacent"])),
        "ext_reachable": "true" if pair["ext_reachable"] else "false",
        "crit": number(pair["crit"], 2), "ctrl": number(pair["ctrl_cov"], 2),
        "sw_vers": pair["installed"],
        "H_patch": f"disruption rate {number(pair['disruption_rate'], 2)}, {last}",
    }
    if r_hat is not None:
        values["r_hat"] = number(r_hat, agents.score_decimals)
    return values
