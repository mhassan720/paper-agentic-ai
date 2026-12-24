"""Operation of the framework: assess pairs (Phase 3) and learn from observed outcomes (Phase 4).

The experiments answer every decision with the outcome model of Section 6.2.2. In operation
the outcomes are observed by the organisation and arrive later, so the state of the policies is
kept on disk between `assess` and `feedback`.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.storage import read_state, write_state
from ..data.weaknesses import WeaknessCatalogue
from ..environment.outcomes import Outcome
from ..environment.pairing import build_pairs
from .deliberation import deliberate
from .loop import Framework, State, Stream
from .protocol import Proposed, effective_parameters

OUTCOME_COLUMNS = ["pair_id", "applied_without_disruption", "exploited", "exposure_reduction", "accepted"]


def _state_file(cfg) -> Path:
    return cfg.work("operation", "state.pkl")


def _load(runtime) -> tuple[Framework, State]:
    """The stored state, or the state after calibration if nothing has been assessed yet."""
    path = _state_file(runtime.cfg)
    if path.is_file():
        return Framework(runtime.cfg, runtime.environment, effective_parameters(runtime.cfg)), read_state(path)
    proposed = Proposed(runtime)
    return proposed.framework, proposed.warm.clone()


def select_pairs(runtime, organisation: str, cve_ids: list[str] | None) -> pd.DataFrame:
    """Pairs of the chosen organisation; any vulnerability of the corpus can be requested."""
    environment = runtime.environment
    if not cve_ids:
        return environment.split("use_case" if organisation == "use_case" else "evaluation")
    unknown = [c for c in cve_ids if c not in runtime.records]
    if unknown:
        raise ValueError(f"not in the corpus: {unknown}")
    assets = [a for a in environment.assets.values() if a.source == organisation]
    if not assets:
        raise ValueError("the environment was built without the use case")
    rates = environment.rates if organisation == "generated" else None
    pairs = build_pairs([runtime.records[c] for c in cve_ids], assets, environment.topology[organisation],
                        WeaknessCatalogue.load(runtime.cfg), runtime.cfg, rates)
    if pairs.empty:
        raise ValueError(f"no asset of '{organisation}' runs an affected product")
    return pairs


def assess(runtime, organisation: str = "use_case", cve_ids: list[str] | None = None) -> Path:
    """Decision records for every pair, highest joint risk first, and the queue for human review."""
    from ..training.run import require_gate
    cfg = runtime.cfg
    variant = cfg.params.agents.variant
    require_gate(cfg, ("vulnerability", variant, None), ("contextual", variant, None), ("supervisor", "original", None))
    framework, state = _load(runtime)
    # most urgent vulnerabilities first, so that the loop learns nothing from the storage order
    assessed = runtime.assessor().assess(select_pairs(runtime, organisation, cve_ids))
    assessed = assessed.sort_values(["r_hat", "pair_id"], ascending=[False, True]).reset_index(drop=True)
    now = datetime.now(timezone.utc)
    rng = np.random.default_rng([cfg.params.base_seed, int(now.timestamp())])
    decisions, vectors = framework.run(state, Stream.clean(assessed), rng, keep_vectors=True, simulate=False)
    records = deliberate(runtime, assessed, decisions, vectors)
    records.sort(key=lambda r: (r["status"] != "escalated_to_human", -(r["joint_risk"] or 0.0)))
    output = cfg.work("operation", f"decisions-{now:%Y%m%dT%H%M%SZ}.jsonl")
    with open(output, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, default=float) + "\n")
    write_state(_state_file(cfg), state)
    review = [r for r in records if r["human_review_required"]]
    runtime.audit.write("assessed", file=output.name, pairs=len(records), snapshot=runtime.snapshot(),
                        human_review=[f"{r['cve_id']}@{r['asset_id']}" for r in review])
    return output


def read_outcomes(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = [c for c in OUTCOME_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    for column in ("applied_without_disruption", "exploited", "accepted"):
        if not frame[column].isin([0, 1]).all():
            raise ValueError(f"{path}: column '{column}' must contain 0 or 1")
    if not frame.exposure_reduction.between(0, 1).all():
        raise ValueError(f"{path}: column 'exposure_reduction' must contain numbers in [0, 1]")
    if frame.pair_id.duplicated().any():
        raise ValueError(f"{path}: one row per pair expected")
    return frame


def feedback(runtime, path: Path) -> pd.DataFrame:
    """Updates the policies with the outcomes observed for earlier decisions."""
    cfg, outcomes = runtime.cfg, read_outcomes(path)
    if not _state_file(cfg).is_file():
        raise FileNotFoundError("no decisions are waiting for an outcome; run `hiervulex assess` first")
    framework, state = _load(runtime)
    unknown = sorted(set(outcomes.pair_id) - set(state.pending))
    if unknown:
        raise ValueError(f"no decision is waiting for an outcome of {unknown[:5]}")
    rewards = []
    for row in outcomes.itertuples():
        outcome = Outcome(s_p=int(row.applied_without_disruption), s_e=int(row.exploited),
                          s_r=float(row.exposure_reduction), s_d=int(row.accepted))
        rewards.append(framework.learn(state, state.pending.pop(row.pair_id), outcome))
    write_state(_state_file(cfg), state)
    result = outcomes.assign(reward=rewards)
    runtime.audit.write("feedback", outcomes=len(result), waiting=len(state.pending), mean_reward=float(np.mean(rewards)))
    return result
