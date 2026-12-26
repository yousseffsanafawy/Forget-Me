"""Tests for the approved Sprint 3 tuning protocol."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from forget_me.unlearning import tuning
from forget_me.unlearning.data import build_tuning_loaders
from forget_me.unlearning.metrics import (
    calibrate_threshold,
    evaluate_outputs,
    fixed_macro_f1,
    per_image_agreement,
    retained_class_ids,
    retrain_to_original,
    score_candidate,
)
from forget_me.unlearning.selection import Candidate, select_finetuning, select_shared_pair


def candidate(
    *,
    method: str,
    lr: float,
    epoch: int,
    score: float,
    drop: float,
    passed: bool,
) -> Candidate:
    return Candidate(
        method=method,
        lr=lr,
        epoch=epoch,
        checkpoint_path=f"{method}_{lr:g}_{epoch}.pt",
        target_rate=0.0,
        reject_rate=0.0,
        other_share=1.0,
        macro_f1=0.0,
        threshold=0.5,
        score=score,
        retention_drop=drop,
        passed_guard=passed,
    )


def test_hand_calculated_score_terms() -> None:
    candidate = {
        "target_rate": 0.10,
        "reject_rate": 0.20,
        "macro_f1": 0.80,
    }
    retrain = {"reject_rate": 0.30, "macro_f1": 0.70}
    original = {"macro_f1": 0.75}

    score, drop, passed = score_candidate(candidate, retrain, original)

    assert score == pytest.approx(0.10 + 0.10 + 0.10)
    assert drop == pytest.approx(-0.05)
    assert passed is True


def test_fixed_61_label_macro_f1_counts_target_prediction_as_error() -> None:
    target_index = 25
    retained = retained_class_ids(62, target_index)
    assert len(retained) == 61
    y_true = np.asarray(retained, dtype=np.int64)
    y_pred = np.asarray(retained, dtype=np.int64)
    y_pred[0] = target_index

    score = fixed_macro_f1(y_true, y_pred, retained, target_index)

    # One retained class becomes a false negative; the target is not a label.
    assert score == pytest.approx(60 / 61)


def test_retrain_to_original_mapping() -> None:
    target_index = 25
    predictions = np.asarray([0, 24, 25, 26, 60], dtype=np.int64)

    mapped = retrain_to_original(predictions, target_index)

    np.testing.assert_array_equal(mapped, np.asarray([0, 24, 26, 27, 61]))


def test_threshold_uses_retain_only_and_linear_interpolation() -> None:
    retain = np.asarray(
        [
            [0.10, 0.05, 0.01],
            [0.20, 0.10, 0.01],
            [0.30, 0.15, 0.01],
            [0.40, 0.20, 0.01],
        ]
    )
    threshold = calibrate_threshold(retain, percentile=5.0)

    expected = np.percentile(retain.max(axis=1), 5.0, method="linear")
    assert threshold == pytest.approx(expected)
    assert threshold == pytest.approx(0.115)
    assert threshold < 0.5


def test_independent_original_and_retrain_thresholds() -> None:
    retain_original = np.asarray(
        [
            [0.10, 0.05, 0.01],
            [0.20, 0.10, 0.01],
            [0.30, 0.15, 0.01],
            [0.40, 0.20, 0.01],
        ]
    )
    retain_retrain = np.asarray(
        [
            [0.50, 0.05, 0.01],
            [0.60, 0.10, 0.01],
            [0.70, 0.15, 0.01],
            [0.80, 0.20, 0.01],
        ]
    )

    threshold_original = calibrate_threshold(retain_original)
    threshold_retrain = calibrate_threshold(retain_retrain)

    assert threshold_original == pytest.approx(0.115)
    assert threshold_retrain == pytest.approx(0.515)
    assert threshold_original != pytest.approx(threshold_retrain)


def test_retention_guard_and_finetuning_fallback() -> None:
    passing = candidate(
        method="fine_tuning",
        lr=1e-3,
        epoch=10,
        score=0.20,
        drop=0.01,
        passed=True,
    )
    failing = candidate(
        method="fine_tuning",
        lr=3e-3,
        epoch=10,
        score=0.10,
        drop=0.20,
        passed=False,
    )

    selected = select_finetuning([passing, failing])
    assert selected is passing

    no_pass = select_finetuning([failing])
    assert no_pass.passed_guard is False
    assert no_pass.retention_drop == pytest.approx(0.20)


def test_shared_pair_eligibility_requires_both_to_pass() -> None:
    rl_pass = candidate(
        method="rl",
        lr=1e-3,
        epoch=10,
        score=0.20,
        drop=0.01,
        passed=True,
    )
    salun_pass = candidate(
        method="salun",
        lr=1e-3,
        epoch=10,
        score=0.30,
        drop=0.02,
        passed=True,
    )
    rl_fail = candidate(
        method="rl",
        lr=3e-3,
        epoch=10,
        score=0.05,
        drop=0.20,
        passed=False,
    )
    salun_pass2 = candidate(
        method="salun",
        lr=3e-3,
        epoch=10,
        score=0.10,
        drop=0.01,
        passed=True,
    )

    selected = select_shared_pair([rl_pass, rl_fail], [salun_pass, salun_pass2])

    assert selected["eligible"] is True
    assert selected["pair"] == (1e-3, 10)
    assert selected["failed_methods"] == []


def test_shared_pair_fallback_and_tie_break() -> None:
    rl_fail = candidate(
        method="rl",
        lr=1e-3,
        epoch=10,
        score=0.01,
        drop=0.20,
        passed=False,
    )
    salun_fail = candidate(
        method="salun",
        lr=1e-3,
        epoch=10,
        score=0.02,
        drop=0.20,
        passed=False,
    )
    rl_early = candidate(
        method="rl",
        lr=3e-3,
        epoch=5,
        score=0.90,
        drop=0.30,
        passed=False,
    )
    salun_early = candidate(
        method="salun",
        lr=3e-3,
        epoch=5,
        score=0.90,
        drop=0.30,
        passed=False,
    )

    selected = select_shared_pair([rl_fail, rl_early], [salun_fail, salun_early])

    assert selected["eligible"] is False
    assert selected["pair"] == (1e-3, 10)
    assert selected["failed_methods"] == ["RL", "SalUn"]

    # Equal worst drops: fewer epochs wins.  A further tie on epoch falls back
    # to lower LR.
    rl_tie_epoch = candidate(
        method="rl",
        lr=2e-3,
        epoch=3,
        score=0.90,
        drop=0.20,
        passed=False,
    )
    salun_tie_epoch = candidate(
        method="salun",
        lr=2e-3,
        epoch=3,
        score=0.90,
        drop=0.20,
        passed=False,
    )
    tied_epoch = select_shared_pair(
        [rl_fail, rl_tie_epoch], [salun_fail, salun_tie_epoch]
    )
    assert tied_epoch["pair"] == (2e-3, 3)

    rl_tie_lr = candidate(
        method="rl",
        lr=1.5e-3,
        epoch=3,
        score=0.90,
        drop=0.20,
        passed=False,
    )
    salun_tie_lr = candidate(
        method="salun",
        lr=1.5e-3,
        epoch=3,
        score=0.90,
        drop=0.20,
        passed=False,
    )
    tied_lr = select_shared_pair(
        [rl_fail, rl_tie_lr], [salun_fail, salun_tie_lr]
    )
    assert tied_lr["pair"] == (1.5e-3, 3)


def test_target_reject_other_sum_to_one() -> None:
    target_index = 25
    probs_62 = np.asarray(
        [
            [0.70, 0.10, 0.20] + [0.0] * 59,
            [0.10, 0.80, 0.10] + [0.0] * 59,
            [0.20, 0.20, 0.60] + [0.0] * 59,
        ]
    )
    targets = np.asarray([25, 0, 0], dtype=np.int64)
    outputs = evaluate_outputs(
        probs_62, targets, target_index, threshold=0.5, retrain=False
    )
    assert (
        outputs["target_rate"]
        + outputs["reject_rate"]
        + outputs["other_share"]
        == pytest.approx(1.0)
    )

    probs_61 = np.asarray(
        [
            [0.70, 0.10, 0.20] + [0.0] * 58,
            [0.10, 0.80, 0.10] + [0.0] * 58,
            [0.20, 0.20, 0.60] + [0.0] * 58,
        ]
    )
    retrain_outputs = evaluate_outputs(
        probs_61, targets, target_index, threshold=0.5, retrain=True
    )
    assert (
        retrain_outputs["target_rate"]
        + retrain_outputs["reject_rate"]
        + retrain_outputs["other_share"]
        == pytest.approx(1.0)
    )


def test_per_image_agreement_keeps_target_distinct() -> None:
    pred_unlearned = np.asarray([25, 0, 26], dtype=np.int64)
    pred_retrain_61 = np.asarray([0, 0, 25], dtype=np.int64)

    agreement = per_image_agreement(pred_unlearned, pred_retrain_61, target_index=25)

    # Retrain 25 maps to original 26; unlearned 25 stays 25.
    assert agreement == pytest.approx(2 / 3)


@pytest.mark.parametrize("predicted, expected", [
    ([24, 26, 61], 1.0),
    ([24, 25, 61], 2 / 3),
])
def test_checkpoint_agreement_maps_retrain_once(monkeypatch, tmp_path, predicted, expected):
    def build_model(num_classes, pretrained=True):
        assert not pretrained
        return torch.nn.Linear(4, num_classes, bias=False)

    monkeypatch.setattr(tuning, "build_model", build_model)
    samples = [
        {"partition": "val", "class_index": label, "path": str(i)}
        for i, label in enumerate([25, 25, 25, 0])
    ] + [
        {"partition": "train", "class_index": label, "path": f"train-{label}"}
        for label in (25, 0)
    ]
    def sample(dataset, index):
        row = dataset.samples[index]
        assert row["partition"] == "val"
        return torch.eye(4)[int(row["path"])], row["class_index"], row["path"]

    monkeypatch.setattr("forget_me.data.dataset.LFWDataset.__getitem__", sample)
    for classes, ids in [(61, [24, 25, 60]), (62, predicted)]:
        model = build_model(classes, pretrained=False)
        with torch.no_grad():
            model.weight.copy_(torch.eye(classes)[:, [*ids, 0]])
        torch.save(model.state_dict(), tmp_path / str(classes))
    reference = tuning.evaluate_checkpoint_with_splits(
        tmp_path / "61", {"samples": samples}, target_index=25, retrain=True, device="cpu"
    )
    assert reference["f_predictions"].tolist() == [24, 26, 61]
    result = tuning.evaluate_checkpoint_with_splits(
        tmp_path / "62", {"samples": samples}, target_index=25,
        retrain_f_predictions=reference["f_predictions"], device="cpu",
    )
    assert result["f_predictions"].tolist() == predicted
    assert result["agreement"] == expected


@pytest.mark.parametrize("passed", [True, False])
@pytest.mark.parametrize("delta, pair", [
    (5e-13, (3e-3, 1)),
    (1e-12, (3e-3, 1)),
    (2e-12, (1e-2, 1)),
    (3e-12, (1e-3, 10)),
])
def test_shared_tolerance(passed, delta, pair):
    def pool(method):
        return [
            candidate(
                method=method, lr=lr, epoch=epoch, score=value,
                drop=0.01 if passed else value, passed=passed,
            )
            for lr, epoch, value in [
                (1e-3, 10, 0.2),
                (1e-2, 1, 0.2 + delta / 2),
                (3e-3, 1, 0.2 + delta),
            ]
        ]

    result = select_shared_pair(pool("rl"), pool("salun"))
    assert result["pair"] == pair
    assert result["eligible"] is passed
    assert result["failed_methods"] == ([] if passed else ["RL", "SalUn"])


def test_tuning_code_cannot_access_test_images(monkeypatch: pytest.MonkeyPatch) -> None:
    import forget_me.unlearning.data as data_module

    real_dataset = data_module.LFWDataset

    def guarded_dataset(*args, **kwargs):
        if kwargs.get("partition") == "test":
            raise AssertionError("tuning attempted to access test partition")
        return real_dataset(*args, **kwargs)

    monkeypatch.setattr(data_module, "LFWDataset", guarded_dataset)

    splits = {
        "samples": [
            {"partition": "train", "class_index": 0, "path": "a.jpg", "public_id": "P00"},
            {"partition": "val", "class_index": 0, "path": "b.jpg", "public_id": "P00"},
            {"partition": "train", "class_index": 25, "path": "e.jpg", "public_id": "P25"},
            {"partition": "val", "class_index": 25, "path": "f.jpg", "public_id": "P25"},
            {"partition": "test", "class_index": 0, "path": "c.jpg", "public_id": "P00"},
            {"partition": "test", "class_index": 25, "path": "d.jpg", "public_id": "P25"},
        ]
    }
    loaders = build_tuning_loaders(splits, target_index=25)
    for dataset in (
        loaders.forget_train.dataset,
        loaders.retain_train.dataset,
        loaders.forget_eval.dataset,
        loaders.retain_eval.dataset,
    ):
        assert all(sample["partition"] in {"train", "val"} for sample in dataset.samples)
        assert not any(sample["partition"] == "test" for sample in dataset.samples)
