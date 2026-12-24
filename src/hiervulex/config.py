"""Configuration loading and validation.

`configs/paths.yaml` ships empty on purpose. A stage asks for the paths it needs
through :meth:`Config.require`, which reports every unset or missing entry at once.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import yaml


def _repository() -> Path:
    """Directory that holds configs/: the checkout, or the working directory of a regular install."""
    checkout = Path(__file__).resolve().parents[2]
    return next((d for d in (checkout, Path.cwd()) if (d / "configs" / "experiment.yaml").is_file()), checkout)


REPOSITORY = _repository()

RAW = ["raw.nvd_dir", "raw.epss_csv", "raw.epss_out_of_time_csv", "raw.kev_json", "raw.exploitdb_csv",
       "raw.cwe_xml", "raw.capec_file", "raw.attack_stix"]
USE_CASE = ["use_case.asset_inventory", "use_case.segments", "use_case.permitted_flows",
            "use_case.software_inventory", "use_case.control_coverage", "use_case.change_history"]
SCENARIO = ["use_case.alerts", "use_case.triage_decisions"]
REVIEW = ["analyst_review.case_records", "analyst_review.questionnaire"]


class ConfigError(RuntimeError):
    """A required setting is absent, malformed or points to nothing."""


class Node(dict):
    """Dictionary with attribute access, used for nested configuration blocks."""

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):            # protocol lookups, e.g. by pickle
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError as error:
            raise ConfigError(f"configuration entry '{name}' is missing") from error

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def __deepcopy__(self, memo: dict) -> "Node":
        return Node({k: copy.deepcopy(v, memo) for k, v in self.items()})


def _wrap(value: Any) -> Any:
    if isinstance(value, dict):
        return Node({k: _wrap(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_wrap(v) for v in value]
    return value


def read_yaml(path: Path) -> Node:
    if not path.is_file():
        raise ConfigError(f"configuration file not found: {path}")
    with open(path, encoding="utf-8") as handle:
        content = yaml.safe_load(handle)
    if not isinstance(content, dict):
        raise ConfigError(f"{path} does not contain a mapping")
    return _wrap(content)


class Config:
    """Paths, parameters and control taxonomy of one run."""

    def __init__(self, paths_file: Path, parameters_file: Path, taxonomy_file: Path,
                 prompts_dir: Path) -> None:
        self.paths_file = Path(paths_file).resolve()
        self.paths = read_yaml(self.paths_file)
        self.params = read_yaml(Path(parameters_file))
        self.taxonomy = read_yaml(Path(taxonomy_file))
        self.prompts_dir = Path(prompts_dir)
        self._validate()

    @classmethod
    def load(cls, paths_file: str | Path | None = None,
             parameters_file: str | Path | None = None) -> "Config":
        base = REPOSITORY / "configs"
        return cls(Path(paths_file or base / "paths.yaml"),
                   Path(parameters_file or base / "experiment.yaml"),
                   base / "control_taxonomy.yaml", base / "prompts")

    # -- validation ------------------------------------------------------------
    def _validate(self) -> None:
        p = self.params
        problems = []
        if abs(sum(p.reward.values()) - 1.0) > 1e-9:
            problems.append("reward weights must sum to one (Equation 27)")
        if abs(sum(p.exposure.values()) - 1.0) > 1e-9:
            problems.append("exposure coefficients must sum to one (Equation 3)")
        zones = p.environment.zones
        if abs(sum(z.probability for z in zones.values()) - 1.0) > 1e-9:
            problems.append("zone probabilities must sum to one")
        for name, zone in zones.items():
            unknown = set(zone.adjacent) - set(zones)
            if unknown:
                problems.append(f"zone '{name}' lists unknown neighbours {sorted(unknown)}")
        for name, profile in p.environment.profiles.items():
            if len(profile.zone_offset) != len(zones):
                problems.append(f"profile '{name}' needs one zone offset per zone")
            elif min(z.probability + o for z, o in zip(zones.values(), profile.zone_offset)) < 0:
                problems.append(f"profile '{name}' has a negative zone probability")
            elif abs(sum(profile.zone_offset)) > 1e-9:
                problems.append(f"zone offsets of profile '{name}' must sum to zero")
        actions = p.decision.actions
        for table in ("risk_removed", "disruption_factor"):
            if set(p.decision[table]) != set(actions):
                problems.append(f"decision.{table} must cover exactly {actions}")
        if problems:
            raise ConfigError("invalid parameters:\n  - " + "\n  - ".join(problems))

    # -- paths -----------------------------------------------------------------
    def _raw_value(self, key: str) -> Any:
        node: Any = self.paths
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                return None
            node = node[part]
        return node

    def _resolve(self, value: str) -> Path:
        path = Path(str(value)).expanduser()
        return path if path.is_absolute() else (self.paths_file.parent / path).resolve()

    def problems(self, keys: Iterable[str]) -> list[str]:
        found = []
        for key in keys:
            value = self._raw_value(key)
            if value in (None, ""):
                found.append(f"{key} is not set")
            elif key.startswith("models."):
                continue                       # may be a Hugging Face identifier
            elif key != "work_dir" and not self._resolve(value).exists():
                found.append(f"{key} points to a path that does not exist: {self._resolve(value)}")
        return found

    def require(self, keys: Iterable[str]) -> None:
        found = self.problems(["work_dir", *keys])
        if found:
            raise ConfigError(
                f"{self.paths_file} is incomplete:\n  - " + "\n  - ".join(found)
                + "\nSee README.md (Setting the paths) and docs/DATA.md for what each entry must contain.")

    def path(self, key: str) -> Path:
        self.require([key])
        return self._resolve(self._raw_value(key))

    def model(self, key: str) -> str:
        """Local directory of a base model, or its Hugging Face identifier."""
        self.require([f"models.{key}"])
        value = str(self._raw_value(f"models.{key}"))
        local = self._resolve(value)
        return str(local) if local.exists() else value

    def is_set(self, key: str) -> bool:
        return self._raw_value(key) not in (None, "")

    def work(self, *parts: str) -> Path:
        self.require([])
        target = self._resolve(self.paths["work_dir"]).joinpath(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def seeds(self) -> list[int]:
        return [self.params.base_seed + i for i in range(self.params.runs)]
