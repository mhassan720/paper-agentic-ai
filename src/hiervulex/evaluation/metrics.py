"""Accuracy metrics on the exploitation labels (Section 6.2.3)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def f_beta(precision: float, recall: float, beta: float) -> float:
    denominator = beta ** 2 * precision + recall
    return 0.0 if denominator == 0 else (1 + beta ** 2) * precision * recall / denominator


def best_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Score that maximises F1 when every record at or above it is classified as exploited."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    total = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], total, out=np.zeros_like(total), where=total > 0)
    return float(thresholds[np.argmax(f1)])


def recall_at_workload(labels: np.ndarray, scores: np.ndarray, share: float) -> float:
    """Recall among the top `share` of ranked records; ties at the cut count proportionally."""
    size = int(np.ceil(share * len(scores)))
    cut = np.sort(scores)[::-1][size - 1]
    above, tied = scores > cut, scores == cut
    found = labels[above].sum() + labels[tied].sum() * (size - above.sum()) / tied.sum()
    return float(found / labels.sum())


def evaluate(labels: np.ndarray, scores: np.ndarray, threshold: float, workload: float) -> dict[str, float]:
    labels, scores = np.asarray(labels, dtype=int), np.asarray(scores, dtype=float)
    predicted = scores >= threshold
    hits = int((predicted & (labels == 1)).sum())
    precision = hits / predicted.sum() if predicted.any() else 0.0
    recall = hits / labels.sum()
    return {"precision": float(precision), "recall": float(recall), "f1": f_beta(precision, recall, 1.0),
            "auc": float(roc_auc_score(labels, scores)), "f0.5": f_beta(precision, recall, 0.5),
            "f2": f_beta(precision, recall, 2.0), "pr_auc": float(average_precision_score(labels, scores)),
            "recall_at_workload": recall_at_workload(labels, scores, workload)}


def f1_score(labels: np.ndarray, predicted: np.ndarray) -> float:
    hits = np.sum(predicted & (labels == 1))
    total = np.sum(predicted) + np.sum(labels)
    return float(2 * hits / total) if total else 0.0
