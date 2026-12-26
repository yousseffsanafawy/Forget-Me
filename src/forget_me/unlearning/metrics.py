"""Metric definitions for the approved Sprint 3 tuning protocol.

The protocol uses validation data only.  F is the target identity's validation
images; R is all other selected identities' validation images.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import f1_score


def retained_class_ids(num_classes: int, target_index: int) -> list[int]:
    """Explicit fixed label list: all classes except the forgotten target."""
    if not 0 <= target_index < num_classes:
        raise ValueError(f"target_index {target_index} outside 0..{num_classes - 1}")
    return [index for index in range(num_classes) if index != target_index]


def retrain_to_original(
    predictions: np.ndarray | Sequence[int], target_index: int
) -> np.ndarray:
    """Map a 61-way Retrain prediction to the common original class-ID space.

    Retrain uses new = old if old < target else old - 1.  The target is absent.
    """
    values = np.asarray(predictions, dtype=np.int64)
    if values.ndim != 1:
        raise ValueError("predictions must be one-dimensional")
    if np.any(values < 0) or np.any(values >= 61):
        raise ValueError("Retrain predictions must be in 0..60")
    return np.where(values < target_index, values, values + 1)


def calibrate_threshold(probabilities: np.ndarray, percentile: float = 5.0) -> float:
    """Per-model threshold: 5th percentile of max softmax on retain validation.

    Uses explicit linear interpolation, matching numpy's default ``linear`` method.
    """
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError("probabilities must be a non-empty 2D array")
    if not 0 <= percentile <= 100:
        raise ValueError("percentile must be in 0..100")
    return float(np.percentile(values.max(axis=1), percentile, method="linear"))


def evaluate_outputs(
    probabilities: np.ndarray,
    targets: np.ndarray,
    target_index: int,
    threshold: float,
    *,
    retrain: bool = False,
    num_classes: int = 62,
) -> dict[str, np.ndarray | float]:
    """Compute target/rejection/other shares and predictions for one split.

    For a 62-way model, target_rate is the recognized-target share (target argmax
    with confidence >= threshold).  For a 61-way Retrain model, target_rate is 0
    because the target output is absent; rejection is based on its own 61-way
    max-softmax threshold.  Predictions are returned in the common original
    class-ID space, with the forgotten target retained as a distinct output for
    62-way models.
    """
    probs = np.asarray(probabilities, dtype=np.float64)
    targets_array = np.asarray(targets, dtype=np.int64)
    if probs.ndim != 2:
        raise ValueError("probabilities must be 2D")
    if probs.shape[0] != targets_array.shape[0]:
        raise ValueError("probabilities and targets must have the same length")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in 0..1")

    if retrain:
        if probs.shape[1] != num_classes - 1:
            raise ValueError(f"Retrain probabilities must have {num_classes - 1} columns")
        new_predictions = probs.argmax(axis=1)
        max_prob = probs.max(axis=1)
        predictions = retrain_to_original(new_predictions, target_index)
        rejected = max_prob < threshold
        target_rate = 0.0
        reject_rate = float(rejected.mean()) if len(rejected) else 0.0
        other_share = 1.0 - reject_rate
    else:
        if probs.shape[1] != num_classes:
            raise ValueError(f"model probabilities must have {num_classes} columns")
        predictions = probs.argmax(axis=1)
        max_prob = probs.max(axis=1)
        recognized = (predictions == target_index) & (max_prob >= threshold)
        rejected = max_prob < threshold
        other = ~(recognized | rejected)
        target_rate = float(recognized.mean()) if len(recognized) else 0.0
        reject_rate = float(rejected.mean()) if len(rejected) else 0.0
        other_share = float(other.mean()) if len(other) else 0.0

    return {
        "target_rate": target_rate,
        "reject_rate": reject_rate,
        "other_share": other_share,
        "predictions": predictions.astype(np.int64),
    }


def fixed_macro_f1(
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int],
    retained_ids: Sequence[int],
    target_index: int,
) -> float:
    """Macro-F1 over the explicit 61 retained IDs.

    The forgotten target is excluded from the label list.  All predictions are
    kept, so predicting the target for a retained image counts as an error.
    """
    retained = np.asarray(list(retained_ids), dtype=np.int64)
    if len(retained) != 61:
        raise ValueError("retained_ids must contain exactly 61 class IDs")
    if target_index in set(int(value) for value in retained):
        raise ValueError("retained_ids must exclude the forgotten target")
    true_values = np.asarray(y_true, dtype=np.int64)
    pred_values = np.asarray(y_pred, dtype=np.int64)
    if true_values.shape != pred_values.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if np.any(np.isin(true_values, [target_index])):
        raise ValueError("retention evaluation must not contain the forgotten target")
    return float(
        f1_score(
            true_values,
            pred_values,
            labels=retained,
            average="macro",
            zero_division=0,
        )
    )


def evaluate_split(
    probabilities: np.ndarray,
    targets: np.ndarray,
    target_index: int,
    threshold: float,
    *,
    retrain: bool = False,
    num_classes: int = 62,
    compute_macro: bool = True,
) -> dict[str, np.ndarray | float | None]:
    """Evaluate one validation split and compute fixed-list macro-F1.

    Macro-F1 is defined for R only; F evaluation leaves it as ``None`` because
    F contains the forgotten target, which is not a retained label.
    """
    outputs = evaluate_outputs(
        probabilities,
        targets,
        target_index,
        threshold,
        retrain=retrain,
        num_classes=num_classes,
    )
    predictions = np.asarray(outputs["predictions"], dtype=np.int64)
    macro = None
    if compute_macro:
        macro = fixed_macro_f1(
            np.asarray(targets, dtype=np.int64),
            predictions,
            retained_class_ids(num_classes, target_index),
            target_index,
        )
    return {
        **outputs,
        "macro_f1": macro,
    }


def per_image_agreement(
    pred_unlearned: np.ndarray | Sequence[int],
    pred_retrain: np.ndarray | Sequence[int],
    target_index: int,
) -> float:
    """Per-image agreement on F after mapping Retrain to original class IDs.

    The forgotten target remains a distinct output; Retrain never predicts it.
    """
    return common_space_agreement(pred_unlearned, retrain_to_original(pred_retrain, target_index))


def common_space_agreement(
    pred_unlearned: np.ndarray | Sequence[int],
    pred_retrain: np.ndarray | Sequence[int],
) -> float:
    """Compare predictions already expressed in the Original class-ID space."""
    unlearned = np.asarray(pred_unlearned, dtype=np.int64)
    retrain = np.asarray(pred_retrain, dtype=np.int64)
    if unlearned.shape != retrain.shape:
        raise ValueError("prediction arrays must have the same length")
    return float(np.mean(unlearned == retrain)) if len(unlearned) else 0.0


def retention_drop(retain_f1_original: float, retain_f1_unlearned: float) -> float:
    """Positive means the unlearned model lost retained macro-F1."""
    return float(retain_f1_original - retain_f1_unlearned)


def score_candidate(
    candidate: dict[str, float],
    retrain_reference: dict[str, float],
    original_reference: dict[str, float],
) -> tuple[float, float, bool]:
    """Return (score, retention drop, guard pass).

    Lower score is better.  A candidate passes when
    retainF1_Original - retainF1_unlearned <= 0.05.
    """
    score = float(
        candidate["target_rate"]
        + abs(candidate["reject_rate"] - retrain_reference["reject_rate"])
        + abs(candidate["macro_f1"] - retrain_reference["macro_f1"])
    )
    drop = retention_drop(
        float(original_reference["macro_f1"]),
        float(candidate["macro_f1"]),
    )
    return score, drop, bool(drop <= 0.05)
