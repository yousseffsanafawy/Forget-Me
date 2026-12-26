"""Checkpoint evaluation and tuning records for Sprint 3."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from forget_me.models.resnet import build_model
from forget_me.unlearning.data import build_tuning_loaders
from forget_me.unlearning.metrics import (
    calibrate_threshold,
    common_space_agreement,
    evaluate_split,
    score_candidate,
)
from forget_me.unlearning.selection import Candidate


def _collect_probabilities(
    loader: DataLoader, model: torch.nn.Module, device: str | torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probabilities: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    with torch.no_grad():
        for images, labels, _ in loader:
            logits = model(images.to(device))
            probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
            targets.append(labels.numpy())
    if not probabilities:
        raise ValueError("evaluation loader produced no batches")
    return np.concatenate(probabilities, axis=0), np.concatenate(targets, axis=0)


def evaluate_checkpoint_with_splits(
    checkpoint_path: str | Path,
    splits: dict[str, Any],
    *,
    target_index: int,
    retrain: bool = False,
    num_classes: int = 62,
    retrain_f_predictions: np.ndarray | None = None,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate F/R. Both returned predictions and retrain_f_predictions use Original IDs."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model_num_classes = 61 if retrain else num_classes
    model = build_model(model_num_classes, pretrained=False).to(device)
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    loaders = build_tuning_loaders(splits, target_index)
    probs_f, targets_f = _collect_probabilities(loaders.forget_eval, model, device)
    probs_r, targets_r = _collect_probabilities(loaders.retain_eval, model, device)
    threshold = calibrate_threshold(probs_r, percentile=5.0)

    f_metrics = evaluate_split(
        probs_f,
        targets_f,
        target_index,
        threshold,
        retrain=retrain,
        num_classes=num_classes,
        compute_macro=False,
    )
    r_metrics = evaluate_split(
        probs_r,
        targets_r,
        target_index,
        threshold,
        retrain=retrain,
        num_classes=num_classes,
    )
    agreement = None
    if retrain_f_predictions is not None and not retrain:
        agreement = common_space_agreement(
            np.asarray(f_metrics["predictions"]),
            np.asarray(retrain_f_predictions),
        )

    return {
        "checkpoint_path": str(checkpoint_path),
        "retrain": retrain,
        "threshold": threshold,
        "target_rate": float(f_metrics["target_rate"]),
        "reject_rate": float(f_metrics["reject_rate"]),
        "other_share": float(f_metrics["other_share"]),
        "macro_f1": float(r_metrics["macro_f1"]),
        "agreement": agreement,
        "median_max_confidence_r": float(np.median(probs_r.max(axis=1))),
        "f_predictions": np.asarray(f_metrics["predictions"], dtype=np.int64),
        "r_predictions": np.asarray(r_metrics["predictions"], dtype=np.int64),
        "f_targets": np.asarray(targets_f, dtype=np.int64),
        "r_targets": np.asarray(targets_r, dtype=np.int64),
    }


def make_candidate(
    *,
    method: str,
    lr: float,
    epoch: int,
    checkpoint_path: str | Path,
    metrics: dict[str, Any],
    retrain_reference: dict[str, Any],
    original_reference: dict[str, Any],
) -> Candidate:
    score, drop, passed = score_candidate(
        {
            "target_rate": metrics["target_rate"],
            "reject_rate": metrics["reject_rate"],
            "macro_f1": metrics["macro_f1"],
        },
        {
            "reject_rate": retrain_reference["reject_rate"],
            "macro_f1": retrain_reference["macro_f1"],
        },
        {
            "macro_f1": original_reference["macro_f1"],
        },
    )
    return Candidate(
        method=method,
        lr=float(lr),
        epoch=int(epoch),
        checkpoint_path=str(checkpoint_path),
        target_rate=float(metrics["target_rate"]),
        reject_rate=float(metrics["reject_rate"]),
        other_share=float(metrics["other_share"]),
        macro_f1=float(metrics["macro_f1"]),
        threshold=float(metrics["threshold"]),
        score=float(score),
        retention_drop=float(drop),
        passed_guard=bool(passed),
        agreement=metrics.get("agreement"),
        median_max_confidence_r=float(metrics["median_max_confidence_r"]),
    )
