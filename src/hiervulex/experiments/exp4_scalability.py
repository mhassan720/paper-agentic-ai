"""Experiment 4: scalability (Section 6.6, Table 18)."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..agents.cache import CachedGenerator
from ..baselines.llm import average_pairs, single_agent_outputs
from ..data.features import record_table
from ..data.weaknesses import WeaknessCatalogue
from ..environment.pairing import build_pairs
from ..evaluation.report import Report, mean_std
from ..evaluation.statistics import wilcoxon
from ..pipeline.deliberation import deliberate
from ..pipeline.loop import Stream, vulnerability_scores
from ..pipeline.protocol import Proposed, labels_of, shuffled
from .exp1_accuracy import f1_runs, resampled
from .systems import PROPOSED, Systems, flat_scores, single_agent_scores


ATTENTION = "attention (not in total)"


@dataclass
class Volume:
    """The fixed evaluation split together with n additional unlabelled records."""

    size: int
    additional: pd.DataFrame          # their pairs
    unpaired: list                    # additional records without an affected asset


def build_volume(runtime, size: int, catalogue: WeaknessCatalogue) -> Volume:
    cfg, environment = runtime.cfg, runtime.environment
    rng = np.random.default_rng([cfg.params.base_seed, 30])
    pool = runtime.corpus.unlabelled()
    if size > len(pool):
        raise ValueError(f"the corpus holds {len(pool)} unlabelled records, {size} requested")
    # volumes are nested: a larger one contains the records of the smaller ones
    records = [pool[i] for i in rng.permutation(len(pool))[:size]]
    assets = [a for a in environment.assets.values() if a.source == "generated"]
    pairs = build_pairs(records, assets, environment.topology["generated"], catalogue, cfg, environment.rates, rng,
                        cfg.params.experiments.scalability.pairs_per_record).assign(split="additional")
    paired = set(pairs.cve_id)
    return Volume(size, pairs, [r for r in records if r.cve_id not in paired])


class Stopwatch:
    """Wall-clock time by stage. Models are loaded before the clock starts."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}

    def measure(self, stage: str, function, *arguments, **options):
        start = time.perf_counter()
        result = function(*arguments, **options)
        self.seconds[stage] = self.seconds.get(stage, 0.0) + time.perf_counter() - start
        return result


def _warm(runtime, agent, values: dict) -> None:
    """Loads the engine and the adapter of an agent outside the measurement."""
    runtime.factory.generator.generate(agent.spec, agent.prompts([values]))


def _attention(runtime, frame: pd.DataFrame, watch: Stopwatch | None) -> pd.DataFrame:
    """Attention artefacts. The serving engine does not expose them, so they need additional
    forward passes, which are timed as a stage of their own and left out of the total."""
    store = runtime.reader.store
    runtime.factory.generator, uncached = CachedGenerator(runtime.backend, runtime.store), runtime.factory.generator
    try:
        assessor = runtime.assessor("original")
        assessor.attention = None
        assessor.assess(frame)                       # completions, so that only the read-out is timed below
        assessor.attention = runtime.reader
        if watch is None:
            stored = assessor.assess(frame)
        else:
            runtime.reader.store = None
            stored = watch.measure(ATTENTION, assessor.assess, frame)
    finally:
        runtime.reader.store, runtime.factory.generator = store, uncached
    return stored[[c for c in stored.columns if c.startswith("att_")]]


def time_pass(runtime, proposed: Proposed, evaluation: pd.DataFrame, volume: Volume,
              time_attention: bool) -> dict[str, dict[str, float]]:
    """Seconds per stage of the three systems in one uncached pass over the whole volume."""
    from ..agents.prompts import contextual_values, vulnerability_values
    frame = pd.concat([volume.additional, evaluation], ignore_index=True)
    alone = record_table(volume.unpaired) if volume.unpaired else None
    cached = runtime.factory.generator
    runtime.factory.generator = CachedGenerator(runtime.backend, None)
    try:
        results = {}
        example = frame.iloc[0].to_dict()
        single = Stopwatch()
        agent = runtime.factory.single()
        _warm(runtime, agent, {**contextual_values(example, None, runtime.cfg.params.agents),
                               **vulnerability_values(runtime.records[example["cve_id"]], runtime.cfg.params.agents)})
        risk, exposure = single.measure("single_agent", single_agent_outputs, runtime, frame)
        single.measure("aggregation", average_pairs, frame, risk, exposure)
        results["Single-Agent"] = dict(single.seconds)

        def task_tier(watch: Stopwatch, variant: str):
            assessor = runtime.assessor(variant, attention=False)
            _warm(runtime, assessor.vulnerability, vulnerability_values(runtime.records[example["cve_id"]], runtime.cfg.params.agents))
            assessed = watch.measure("task_agents", assessor.assess, frame)
            if alone is not None:
                watch.measure("task_agents", assessor.urgency, alone)
            return assessed

        flat = Stopwatch()
        assessed = task_tier(flat, "independent")
        flat.measure("aggregation", average_pairs, assessed, assessed.r_hat, assessed.exp_hat)
        results["Flat Multi-Agent"] = dict(flat.seconds)

        full = Stopwatch()
        assessed = task_tier(full, "original")
        assessed = assessed.join(_attention(runtime, frame, full if time_attention else None))
        state = proposed.warm.clone()
        decisions, vectors = full.measure("verification, explanation, synthesis", proposed.framework.run, state, Stream.clean(assessed),
                                          np.random.default_rng([proposed.seed, 31]), keep_vectors=True)
        supervisor = runtime.factory.supervisor()
        _warm(runtime, supervisor, dict.fromkeys(supervisor.template.fields, "trusted"))
        full.measure("supervisor_agent", deliberate, runtime, assessed, decisions, vectors, supervisor)
        results[PROPOSED] = dict(full.seconds)
        return results
    finally:
        runtime.factory.generator = cached


def run(runtime) -> None:
    cfg, report = runtime.cfg, Report(runtime.cfg, "experiment4")
    settings, systems = cfg.params.experiments.scalability, Systems(runtime, record_level=False)
    proposed, catalogue = systems.proposed, WeaknessCatalogue.load(cfg)
    records = runtime.corpus.split("evaluation")
    labels, cve_ids = labels_of(records), [r.cve_id for r in records]
    evaluation = runtime.environment.split("evaluation")
    fixed = {"Single-Agent": single_agent_scores(runtime, evaluation, cve_ids).to_numpy(),
             "Flat Multi-Agent": flat_scores(runtime, evaluation, cve_ids).to_numpy()}
    urgency = runtime.urgency(cve_ids)
    timings, accuracy = [], []
    for size in settings.volumes:
        volume = build_volume(runtime, size, catalogue)
        # F1 on the evaluation records after the policies have processed the additional records
        state = proposed.warm.clone()
        rng = np.random.default_rng([proposed.seed, 32])
        proposed.framework.run(state, Stream.clean(shuffled(runtime.assessor().assess(volume.additional), proposed.seed)), rng)
        decisions, _ = proposed.decide(shuffled(runtime.assessed("evaluation"), proposed.seed), state)
        scores = {**fixed, PROPOSED: vulnerability_scores(decisions, urgency).to_numpy()}
        accuracy.append(resampled(labels, scores, systems.thresholds, cfg).assign(volume=size))
        for number in range(settings.timing_passes):
            for system, stages in time_pass(runtime, proposed, evaluation, volume, number == 0).items():
                timings.append({"volume": size, "pass": number, "system": system, **stages, "seconds": sum(v for k, v in stages.items() if k != ATTENTION)})
    timings, accuracy = pd.DataFrame(timings), pd.concat(accuracy)
    report.raw("timings", timings)
    report.raw("accuracy", accuracy)

    rows = []
    for system in ("Single-Agent", "Flat Multi-Agent", PROPOSED):
        row = {"System": system}
        for size in settings.volumes:
            row[f"F1 @{size}"] = round(float(f1_runs(accuracy[accuracy.volume == size], system).mean()), 3)
            row[f"s @{size}"] = round(float(timings[(timings.volume == size) & (timings.system == system)].seconds.mean()), 1)
        rows.append(row)
    full = pd.DataFrame(rows)
    report.table("table18_all_volumes", full, "F1 and wall-clock inference time at every volume")
    report.table("table18", full[["System"] + [c for s in settings.reported for c in (f"F1 @{s}", f"s @{s}")]],
                 "F1 and wall-clock inference time at the reported volumes")
    stages = [c for c in timings.columns if c not in ("volume", "pass", "system", "seconds")]
    report.table("stages", timings.groupby(["volume", "system"], sort=False)[stages + ["seconds"]].mean().round(1).reset_index(),
                 "Mean time per stage in seconds")
    seconds = timings.groupby(["volume", "system"]).seconds.mean().unstack()
    report.table("overhead", pd.DataFrame({
        "Volume": seconds.index, "Overhead over Flat Multi-Agent": [f"{v:.1%}" for v in seconds[PROPOSED] / seconds["Flat Multi-Agent"] - 1]}),
        "Relative overhead of the supervisory tier")
    first, last = settings.volumes[0], settings.volumes[-1]
    test = wilcoxon(f1_runs(accuracy[accuracy.volume == first], PROPOSED), f1_runs(accuracy[accuracy.volume == last], PROPOSED))
    report.table("volume_test", pd.DataFrame([{
        "Smallest": first, "F1 (smallest)": mean_std(f1_runs(accuracy[accuracy.volume == first], PROPOSED)), "Largest": last,
        "F1 (largest)": mean_std(f1_runs(accuracy[accuracy.volume == last], PROPOSED)), "p": test.p_value}]),
        "Accuracy at the smallest and the largest volume")
