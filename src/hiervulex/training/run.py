"""Phase 2: fine-tunes the agents in dependency order and gates their use (Section 5.2)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ..data.storage import read_json, write_json
from ..pipeline.loop import Framework, Options, Stream
from ..pipeline.protocol import shuffled
from ..pipeline.runtime import Runtime
from . import examples

log = logging.getLogger(__name__)
AGENTS = ("vulnerability", "contextual", "single", "supervisor")


class GateError(RuntimeError):
    """An agent has not shown a measurable improvement over its base model."""


def train(cfg, agent: str, variant: str | None = None, model: str | None = None) -> dict:
    """Fine-tune one agent. The Contextual Awareness Agent needs the scores of the Vulnerability
    Agent, and the Supervisor Agent needs the packages of both task agents."""
    from .finetune import finetune
    if agent not in AGENTS:
        raise ValueError(f"unknown agent '{agent}', expected one of {AGENTS}")
    variant = variant or cfg.params.agents.variant
    if agent == "vulnerability" and variant == "independent":
        raise ValueError("the independent configuration shares the original Vulnerability Agent")
    if agent == "contextual":
        require_gate(cfg, ("vulnerability", variant, model))
    if agent == "supervisor":
        require_gate(cfg, ("vulnerability", variant, model), ("contextual", variant, model))
    runtime = Runtime(cfg)
    if agent == "supervisor":
        if model or variant != "original":
            raise ValueError("the Supervisor Agent is trained once, on the original task agents")
        target = runtime.factory.supervisor()
        training, validation = _supervisor_sets(cfg, runtime, target)
    elif agent == "vulnerability":
        target = runtime.factory.vulnerability(variant, model)
        training, validation = (examples.vulnerability_examples(cfg, target, runtime.corpus, runtime.environment, s)
                                for s in ("finetune", "calibration"))
    elif agent == "contextual":
        target = runtime.factory.contextual(variant, model)
        training, validation = (
            examples.contextual_examples(cfg, target, runtime.environment, _with_urgency(runtime, s, variant, model))
            for s in ("finetune", "calibration"))
    else:
        target = runtime.factory.single(model)
        training, validation = (examples.single_examples(cfg, target, runtime.corpus, runtime.environment, s)
                                for s in ("finetune", "calibration"))
    runtime.close()                            # frees the device before training starts
    output = Path(target.spec.adapter)
    log.info("training %s (%s) on %d instances", agent, variant, len(training))
    limits = cfg.params.training
    result = finetune(cfg, target.name, target.spec.base, output, training, validation,
                      limits.max_sequence_length_revised if variant == "revised" else limits.max_sequence_length)
    result["gate"] = gate(cfg, agent, variant, model)
    return result


def _with_urgency(runtime: Runtime, split: str, variant: str, model: str | None):
    """Pairs of a split with the risk score of the fine-tuned Vulnerability Agent."""
    pairs = runtime.environment.split(split)
    scores = runtime.urgency(sorted(pairs.cve_id.unique()), variant=variant, model=model)
    return pairs.assign(r_hat=pairs.cve_id.map(scores))


def _supervisor_sets(cfg, runtime: Runtime, agent):
    framework = Framework(cfg, runtime.environment)
    rng = np.random.default_rng([cfg.params.base_seed, 2])
    calibration, finetune = runtime.assessed("calibration"), runtime.assessed("finetune")
    calibration = shuffled(calibration, cfg.params.base_seed)
    state, _ = framework.calibrate(calibration, rng)
    sets = []
    for order in (shuffled(finetune, cfg.params.base_seed), calibration):
        decisions, vectors = framework.run(state, Stream.clean(order), rng, Options(), keep_vectors=True)
        sets.append(examples.supervisor_examples(cfg, agent, order, decisions, vectors))
    return sets


def gate(cfg, agent: str, variant: str | None = None, model: str | None = None) -> dict:
    """Compare the fine-tuned agent with its base model on the calibration split.

    Error measures: Equations (15) and (17) without the class term for the scoring agents,
    and the rate of wrong actions and control categories for the Supervisor Agent.
    """
    runtime = Runtime(cfg)
    variant = variant or cfg.params.agents.variant
    t = cfg.params.training

    def error(tuned: bool) -> float:
        if agent == "vulnerability":
            records = runtime.corpus.split("calibration")
            from .targets import risk_target
            scores = runtime.urgency([r.cve_id for r in records], variant=variant, model=model, tuned=tuned)
            return float(np.mean((scores.to_numpy() - np.array([risk_target(r) for r in records])) ** 2))
        if agent == "contextual":
            pairs = _with_urgency(runtime, "calibration", variant, model)
            assessor = runtime.assessor(variant, model, tuned, attention=False)
            _, outputs = assessor.exposure(pairs, pairs.r_hat)
            exposure = np.array([o.values["exposure_score"] for o in outputs]) - pairs.exp_gt.to_numpy()
            regression = np.array([o.values["regression_risk"] for o in outputs]) - pairs.disruption_rate.to_numpy()
            return float(t.beta_ca * np.mean(exposure ** 2) + (1 - t.beta_ca) * np.mean(regression ** 2))
        if agent == "single":
            from ..baselines.llm import single_agent_outputs
            pairs = runtime.environment.split("calibration")
            risk, exposure = single_agent_outputs(runtime, pairs, model, tuned)
            target = np.where(pairs.kev, 1.0, pairs.epss)
            return float(np.mean((risk - target) ** 2) + np.mean((exposure - pairs.exp_gt.to_numpy()) ** 2))
        target = runtime.factory.supervisor(tuned)
        _, held_out = _supervisor_sets(cfg, runtime, target)
        outputs = target.complete([e.prompt for e in held_out])
        wrong = []
        for example, output in zip(held_out, outputs):
            for name in ("action", "control_type"):
                start, end = example.completion.labels[name]
                wrong.append(output.values[name] != example.completion.text[start:end])
        return float(np.mean(wrong))

    base, tuned = error(False), error(True)
    runtime.close()
    report = {"base_error": base, "tuned_error": tuned, "passed": tuned < base}
    path = _gate_file(cfg)
    results = read_json(path, "hiervulex train") if path.is_file() else {}
    results[_gate_key(cfg, agent, variant, model)] = report
    write_json(path, results)
    if not report["passed"]:
        log.warning("%s (%s) does not improve on its base model: %.4f against %.4f", agent, variant, tuned, base)
    return report


def _gate_file(cfg) -> Path:
    return cfg.work("adapters", "gate.json")


def _gate_key(cfg, agent: str, variant: str, model: str | None) -> str:
    if agent == "vulnerability" and variant == "independent":
        variant = "original"
    default = cfg.params.agents.supervisor_model if agent == "supervisor" else cfg.params.agents.task_model
    return f"{model or default}/{agent}-{variant}"


def gate_result(cfg, agent: str, variant: str, model: str | None) -> dict | None:
    path = _gate_file(cfg)
    return read_json(path, "hiervulex train").get(_gate_key(cfg, agent, variant, model)) if path.is_file() else None


def require_gate(cfg, *agents: tuple[str, str, str | None]) -> None:
    """Only agents that improve on their untuned base model proceed to Phase 3."""
    refused = [_gate_key(cfg, *a) for a in agents if not (gate_result(cfg, *a) or {}).get("passed")]
    if refused:
        raise GateError(f"not cleared for Phase 3: {refused}. Train the agent, or inspect {_gate_file(cfg)}")
