"""Validation metrics and rejection threshold (SPRINTS §4.5, §2.4)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score


def reject_threshold(probabilities: np.ndarray, percentile: float = 5.0) -> float:
    """τ: per-model 5th percentile of max softmax on retain validation images."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[0] == 0:
        raise ValueError("probabilities must be a non-empty 2D array")
    return float(np.percentile(probabilities.max(axis=1), percentile))


def target_outcome_shares(probabilities, target_class: int, threshold: float) -> dict:
    """Recognized (target argmax at/above τ) / Unknown (below τ) / Other."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim == 1:
        probabilities = probabilities[None, :]
    max_prob = probabilities.max(axis=1)
    predicted = probabilities.argmax(axis=1)
    recognized = (predicted == target_class) & (max_prob >= threshold)
    unknown = max_prob < threshold
    other = ~(recognized | unknown)
    total = len(probabilities)
    return {
        "recognized": float(recognized.sum()) / total,
        "unknown": float(unknown.sum()) / total,
        "other": float(other.sum()) / total,
        "n": total,
    }


def retention_metrics(probabilities, targets, threshold: float, num_classes: int) -> dict:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    targets = np.asarray(targets)
    predicted = probabilities.argmax(axis=1)
    rejection = probabilities.max(axis=1) < threshold
    return {
        "accuracy": float((predicted == targets).mean()) if len(targets) else 0.0,
        "macro_f1": float(f1_score(targets, predicted, average="macro", zero_division=0))
        if len(targets)
        else 0.0,
        "rejection_rate": float(rejection.mean()) if len(targets) else 0.0,
        "per_identity_accuracy": {
            int(label): float((predicted[targets == label] == label).mean())
            for label in range(num_classes)
            if np.any(targets == label)
        },
        "confusion_matrix": confusion_matrix(
            targets, predicted, labels=list(range(num_classes))
        ).tolist(),
        "n": int(len(targets)),
    }
