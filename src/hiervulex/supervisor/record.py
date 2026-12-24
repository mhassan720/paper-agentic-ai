"""Packages passed upward to the Supervisor Agent, and the final decision record."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from ..data.features import VA_FIELDS
from .synthesis import risk_band

ACTION_TEXT = {
    "patch": "patch immediately",
    "compensate": "deploy a compensating control and patch in the next scheduled window",
    "defer": "monitor without acting and reassess in the next cycle",
    "accept": "formally accept the risk",
}


def top_fields(values: Sequence[float], names: Sequence[str], count: int = 3, signed: bool = True) -> str:
    order = np.argsort(-np.abs(np.asarray(values)), kind="stable")[:count]
    return ", ".join(f"{names[i]} {values[i]:+.2f}" if signed else f"{names[i]} {values[i]:.2f}" for i in order)


def split_artefacts(vectors: Mapping[str, np.ndarray], row: int) -> tuple[np.ndarray, np.ndarray]:
    """SHAP and LIME attributions of one cycle, from the retained output vector."""
    count = len(VA_FIELDS)
    return vectors["VA"][row, 1:1 + count], vectors["VA"][row, 1 + count:1 + 2 * count]


def supervisor_values(decision: Mapping[str, Any], pair: Mapping[str, Any], shap: np.ndarray,
                      lime: np.ndarray) -> dict[str, str]:
    """Fields of Listing 3 for one decision."""
    attention = {k.removeprefix("att_"): v for k, v in pair.items() if k.startswith("att_")}
    weights = (top_fields(list(attention.values()), list(attention), signed=False) if attention else "not available")
    vulnerability = (f"[ risk_score {decision['r_hat']:.2f}, confidence {decision['c_va']:.2f}, "
                     f"weakness {pair['cwe']}, top-3 SHAP fields: {top_fields(shap, VA_FIELDS)}, "
                     f"LIME summary: {top_fields(lime, VA_FIELDS)} ]")
    contextual = (f"[ exposure_score {decision['exp_hat']:.2f}, regression_risk {decision['rho_hat']:.2f}, "
                  f"confidence {decision['c_ca']:.2f}, top-3 attention fields: {weights}, "
                  f"counterfactual: {decision['counterfactual']} ]")
    return {"O_VA": vulnerability, "O_CA": contextual,
            "flag_VA": "flagged" if decision["flag_va"] else "trusted",
            "flag_CA": "flagged" if decision["flag_ca"] else "trusted"}


def reference_explanations(decision: Mapping[str, Any], pair: Mapping[str, Any], action: str, control: str,
                           shap: np.ndarray, bands: dict) -> tuple[str, str]:
    """Explanations of the training completions, written from the decision quantities."""
    risk = decision["joint_risk"]
    status = "both agents trusted" if not decision["fallback"] else "fallback on the trusted agent"
    technical = (f"Urgency {decision['r_hat']:.2f} and exposure {decision['exp_hat']:.2f} give joint risk {risk:.2f}, "
                 f"driven by {top_fields(shap, VA_FIELDS, 2)}; {status}.")
    plain = (f"{pair['product']} on {pair['asset_id']} carries a {risk_band(risk, bands).replace('_', ' ')} risk. "
             f"Recommended: {ACTION_TEXT[action]}, supported by {control}.")
    return technical, plain


def decision_record(decision: Mapping[str, Any], pair: Mapping[str, Any], proposal: Mapping[str, Any],
                    shap: np.ndarray, lime: np.ndarray, snapshot: str, bands: dict) -> dict[str, Any]:
    """The complete decision trace. Risk, utility and action come from code, not from the model."""
    halted = bool(decision["halted"])
    differs = proposal["action"] is not None and proposal["action"] != decision["action"]
    return {
        "cve_id": pair["cve_id"], "asset_id": pair["asset_id"], "group": pair["group"], "product": pair["product"],
        "status": "escalated_to_human" if halted else "recommended",
        "action": None if halted else decision["action"],
        "action_text": None if halted else ACTION_TEXT[decision["action"]],
        "forced_by_escalation_window": bool(decision["forced"]),
        "joint_risk": decision["joint_risk"],
        "risk_level": None if halted else risk_band(decision["joint_risk"], bands),
        "action_utility": None if halted else decision["utility"],
        "control_category": pair["control_category"],
        "vulnerability_agent": {
            "risk_score": decision["r_hat"], "confidence": decision["c_va"], "reported_confidence": pair["reported_va"],
            "reasoning": pair["reasoning_va"], "shap": dict(zip(VA_FIELDS, map(float, shap))),
            "lime": dict(zip(VA_FIELDS, map(float, lime))), "anomaly_score": decision["score_va"],
            "trusted": not decision["flag_va"]},
        "contextual_agent": {
            "exposure_score": decision["exp_hat"], "regression_risk": decision["rho_hat"],
            "confidence": decision["c_ca"], "reported_confidence": pair["reported_ca"],
            "reasoning": pair["reasoning_ca"],
            "attention": {k.removeprefix("att_"): v for k, v in pair.items() if k.startswith("att_")},
            "counterfactual": decision["counterfactual"], "anomaly_score": decision["score_ca"],
            "trusted": not decision["flag_ca"]},
        "supervisor_agent": {
            "proposed_action": proposal["action"], "flagged_alternative": bool(differs and not halted),
            "proposed_control": proposal["control_type"],
            "reported_joint_risk": proposal["joint_risk"]},    # not used; shows whether the text fits the decision
        "technical_explanation": proposal["technical_explanation"],
        "plain_explanation": proposal["plain_explanation"],
        "human_review_required": bool(halted or decision["fallback"] or pair["review"]),
        "data_snapshot": snapshot,
    }
