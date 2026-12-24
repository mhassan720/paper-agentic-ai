"""The repository ships no data and refuses to run without the reproducer's paths."""

from pathlib import Path

import pytest
import yaml

from hiervulex.cli import main
from hiervulex.config import RAW, REPOSITORY, REVIEW, SCENARIO, USE_CASE, Config, ConfigError


def leaves(node, prefix=""):
    for key, value in node.items():
        yield from leaves(value, f"{prefix}{key}.") if isinstance(value, dict) else [(prefix + key, value)]


def test_shipped_paths_are_empty(cfg):
    assert all(value is None for _, value in leaves(cfg.paths))


def test_every_required_path_is_listed_in_the_paths_file(cfg):
    known = {key for key, _ in leaves(cfg.paths)}
    assert set(RAW + USE_CASE + SCENARIO + REVIEW) | {"work_dir"} <= known
    assert {f"models.{m}" for m in cfg.params.experiments.model_variation} <= known


def test_missing_paths_are_reported_together(cfg):
    with pytest.raises(ConfigError) as error:
        cfg.require(RAW)
    for key in RAW + ["work_dir"]:
        assert f"{key} is not set" in str(error.value)


@pytest.mark.parametrize("arguments", [
    ["check"], ["prepare"], ["environment"], ["train", "--default"], ["calibrate"], ["assess"],
    ["experiment", "1"], ["experiment", "2"], ["experiment", "3"], ["experiment", "4"], ["experiment", "5"],
    ["experiment", "6"], ["reproduce"]])
def test_no_command_runs_without_paths(arguments, capsys):
    assert main(arguments) == 2
    captured = capsys.readouterr()
    assert "work_dir is not set" in captured.out + captured.err


def test_nonexistent_path_is_refused(tmp_path):
    paths = tmp_path / "paths.yaml"
    paths.write_text(yaml.safe_dump({"raw": {"kev_json": "absent.json"}, "work_dir": "out"}))
    with pytest.raises(ConfigError, match="does not exist"):
        Config.load(paths).path("raw.kev_json")


def test_repository_holds_no_data_files():
    allowed = {".py", ".yaml", ".md", ".txt", ".toml", ""}
    tracked = [p for folder in ("configs", "docs", "scripts", "src", "tests") for p in (REPOSITORY / folder).rglob("*")
               if p.is_file() and "__pycache__" not in p.parts and ".egg-info" not in str(p)]
    assert not [str(p) for p in tracked if Path(p).suffix not in allowed]


def test_invalid_reward_weights_are_refused(tmp_path):
    content = yaml.safe_load((REPOSITORY / "configs" / "experiment.yaml").read_text())
    content["reward"]["exposure"] = 0.9
    changed = tmp_path / "experiment.yaml"
    changed.write_text(yaml.safe_dump(content))
    with pytest.raises(ConfigError, match="reward weights"):
        Config.load(None, changed)
