"""Command line interface. Every command reads configs/paths.yaml and stops if a path it needs is unset."""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import sys
from pathlib import Path

from .config import RAW, REVIEW, SCENARIO, USE_CASE, Config, ConfigError

TASK_MODELS = ["models.llama_3_1_8b", "models.mistral_7b"]
BASELINE_MODELS = ["models.securebert", "models.embedding"]
VARIATION = ["models.llama_3_2_3b", "models.qwen3_8b", "models.gemma_3_12b"]

EXPERIMENTS = {
    1: ("exp1_accuracy", [*TASK_MODELS, *BASELINE_MODELS, "raw.attack_stix"]),
    2: ("exp2_bandits", TASK_MODELS),
    3: ("exp3_integrity", TASK_MODELS),
    4: ("exp4_scalability", TASK_MODELS),
    5: ("exp5_use_case", [*TASK_MODELS, *BASELINE_MODELS, "raw.attack_stix", *SCENARIO]),
    6: ("exp6_explanations", TASK_MODELS),
}
PARTS = {2: ("policies", "sensitivity", "models", "prompts", "assignments"),
         6: ("faithfulness", "traces", "prepare-review", "review")}
# parts that need more than the paths of their experiment
PART_NEEDS = {(2, "models"): VARIATION, (6, "prepare-review"): SCENARIO, (6, "review"): REVIEW}

# every adapter of the evaluation in dependency order: (agent, variant, base model)
DEFAULT_ADAPTERS = [("vulnerability", "original", None), ("contextual", "original", None),
                    ("single", "original", None), ("supervisor", "original", None)]
VARIANT_ADAPTERS = [("contextual", "independent", None), ("vulnerability", "revised", None),
                    ("contextual", "revised", None), ("vulnerability", "trace", None), ("contextual", "trace", None)]


def model_adapters(cfg) -> list[tuple[str, str, str]]:
    return [(agent, "original", model) for model in cfg.params.experiments.model_variation
            if model != cfg.params.agents.task_model for agent in ("vulnerability", "contextual", "single")]


def show(value) -> None:
    print(json.dumps(value, indent=2, default=str))


def check(cfg: Config, args) -> None:
    """Reports which stages can run with the current paths."""
    stages = {
        "prepare": RAW, "environment": [], "environment --use-case": USE_CASE, "train": TASK_MODELS,
        "train --all (variants and models)": [*TASK_MODELS, *VARIATION],
        **{f"experiment {n}": keys for n, (_, keys) in EXPERIMENTS.items()},
        **{f"experiment {n} --part {part}": [*TASK_MODELS, *keys] for (n, part), keys in PART_NEEDS.items()}}
    incomplete = False
    for stage, keys in stages.items():
        missing = cfg.problems(["work_dir", *keys])
        incomplete |= bool(missing)
        print(f"{'ready  ' if not missing else 'blocked'}  {stage}")
        for line in missing:
            print(f"           - {line}")
    if incomplete:
        raise ConfigError(f"{cfg.paths_file} is incomplete")


def prepare(cfg: Config, args) -> None:
    from .data.corpus import prepare as run
    cfg.require(RAW)
    show(run(cfg))


def environment(cfg: Config, args) -> None:
    from .environment.build import build
    cfg.require(USE_CASE if args.use_case else [])
    show(build(cfg, args.use_case))


def train(cfg: Config, args) -> None:
    from .training.run import gate as compare, gate_result, train as run
    if args.all or args.default:
        jobs = [*DEFAULT_ADAPTERS, *(VARIANT_ADAPTERS + model_adapters(cfg) if args.all else [])]
    elif args.agent:
        jobs = [(args.agent, args.variant or cfg.params.agents.variant, args.model)]
    else:
        raise ConfigError("name an agent, or use --default or --all")
    cfg.require([f"models.{model or cfg.params.agents.task_model}" for _, _, model in jobs]
                + ([f"models.{cfg.params.agents.supervisor_model}"] if any(a == "supervisor" for a, *_ in jobs) else []))
    from .agents.agent import adapter_directory
    for agent, variant, model in jobs:
        name = {"agent": agent, "variant": variant, "model": model or "default"}
        trained = (adapter_directory(cfg, agent, variant, model) / "training.json").is_file()
        if not trained or args.force:
            show({**name, **run(cfg, agent, variant, model)})
        elif gate_result(cfg, agent, variant, model) is None:       # interrupted before the comparison
            show({**name, "gate": compare(cfg, agent, variant, model)})
        else:
            print(f"{agent}/{variant}/{model or 'default'}: already trained, use --force to repeat")


def gate(cfg: Config, args) -> None:
    from .training.run import gate as run
    show(run(cfg, args.agent, args.variant, args.model))


def _runtime(cfg: Config):
    from .pipeline.runtime import Runtime
    return Runtime(cfg)


def calibrate(cfg: Config, args) -> None:
    from .pipeline.protocol import calibrate as run
    cfg.require(TASK_MODELS)
    show(run(_runtime(cfg)))


def assess(cfg: Config, args) -> None:
    from .pipeline.operation import assess as run
    cfg.require([*TASK_MODELS, *(RAW if args.cve else [])])
    print(run(_runtime(cfg), args.organisation, args.cve))


def feedback(cfg: Config, args) -> None:
    from .pipeline.operation import feedback as run
    print(run(_runtime(cfg), args.outcomes).to_string(index=False))


def experiment(cfg: Config, args) -> None:
    run_experiments(cfg, [args.number], tuple(args.part or ()))


def run_experiments(cfg: Config, numbers: list[int], parts: tuple[str, ...] = ()) -> None:
    needed: list[str] = []
    for number in numbers:
        allowed = PARTS.get(number, ())
        if set(parts) - set(allowed):
            raise ConfigError(f"experiment {number} has the parts {list(allowed) or 'none'}")
        chosen = parts or tuple(p for p in allowed if number != 6 or p in ("faithfulness", "traces"))
        needed += EXPERIMENTS[number][1] + [k for p in chosen for k in PART_NEEDS.get((number, p), [])]
    cfg.require(list(dict.fromkeys(needed)))
    runtime = _runtime(cfg)
    try:
        for number in numbers:
            module = importlib.import_module(f".experiments.{EXPERIMENTS[number][0]}", __package__)
            module.run(runtime, parts) if parts else module.run(runtime)
    finally:
        runtime.close()


def reproduce(cfg: Config, args) -> None:
    """Every stage of the paper in order. Finished corpora and adapters are kept."""
    cfg.require(list(dict.fromkeys([*RAW, *USE_CASE, *SCENARIO, *TASK_MODELS, *BASELINE_MODELS, *VARIATION])))
    if not cfg.work("corpus", "labelled.parquet").is_file():
        prepare(cfg, args)
    summary = cfg.work("environment", "summary.json")
    if not summary.is_file() or "use_case" not in json.loads(summary.read_text(encoding="utf-8")):
        environment(cfg, argparse.Namespace(use_case=True))
    train(cfg, argparse.Namespace(all=True, default=False, agent=None, force=False))
    if cfg.params.calibration.source == "calibrated":
        calibrate(cfg, args)
    run_experiments(cfg, sorted(EXPERIMENTS))
    run_experiments(cfg, [6], ("prepare-review",))
    if not cfg.problems(REVIEW):
        run_experiments(cfg, [6], ("review",))
    else:
        print("Table 22 needs the records of the review session (analyst_review in the paths file).")


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="hiervulex", description=__doc__)
    top.add_argument("--paths", help="paths file (default: configs/paths.yaml)")
    top.add_argument("--params", help="parameter file (default: configs/experiment.yaml)")
    commands = top.add_subparsers(dest="command", required=True)

    def command(name: str, function, text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=text, description=text)
        sub.set_defaults(function=function)
        return sub

    agents = ("vulnerability", "contextual", "single", "supervisor")
    variants = ("original", "revised", "trace", "independent")
    command("check", check, "show which stages the current paths file allows")
    command("prepare", prepare, "Phase 1: build the corpus, the labels and the splits")
    command("environment", environment, "build the organisational environment and the pairs").add_argument(
        "--use-case", action="store_true", help="add the industrial use case (needs the use_case paths)")
    sub = command("train", train, "Phase 2: fine-tune agents and gate them against their base model")
    sub.add_argument("agent", nargs="?", choices=agents)
    sub.add_argument("--variant", choices=variants)
    sub.add_argument("--model", help="key of the models block, for Table 13")
    sub.add_argument("--default", action="store_true", help="the four adapters of the default configuration")
    sub.add_argument("--all", action="store_true", help="every adapter of the evaluation")
    sub.add_argument("--force", action="store_true", help="train again although an adapter exists")
    sub = command("gate", gate, "repeat the comparison of a fine-tuned agent with its base model")
    sub.add_argument("agent", choices=agents)
    sub.add_argument("--variant", choices=variants)
    sub.add_argument("--model")
    command("calibrate", calibrate, "select the bandit, utility and reward parameters by cross-validation")
    sub = command("assess", assess, "Phase 3: decision records for an organisation")
    sub.add_argument("--organisation", choices=("use_case", "generated"), default="use_case")
    sub.add_argument("--cve", nargs="+", help="assess these vulnerabilities (default: the evaluated pairs)")
    command("feedback", feedback, "Phase 4: update the policies with observed outcomes").add_argument(
        "outcomes", type=Path, help="CSV file, columns in docs/DATA.md")
    sub = command("experiment", experiment, "run one experiment of Section 6")
    sub.add_argument("number", type=int, choices=sorted(EXPERIMENTS))
    sub.add_argument("--part", action="append", help=f"only this part; {PARTS}")
    command("reproduce", reproduce, "run every stage and experiment")
    return top


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)      # reports every font it embeds
    args = parser().parse_args(argv)
    try:
        args.function(Config.load(args.paths, args.params), args)
    except (ConfigError, FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
