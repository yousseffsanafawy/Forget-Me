"""Tuning data construction with a hard test-partition guard."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from forget_me.data.dataset import LFWDataset, load_splits
from forget_me.unlearning.metrics import retained_class_ids


class RandomLabelDataset(Dataset):
    """Wrap a forget-train dataset with one fixed wrong label per image."""

    def __init__(self, base: Dataset, random_labels: np.ndarray) -> None:
        if len(base) != len(random_labels):
            raise ValueError("base dataset and random labels must have equal length")
        self.base = base
        self.random_labels = np.asarray(random_labels, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        image, _true_label, path = self.base[index]
        return image, int(self.random_labels[index]), path


@dataclass(frozen=True)
class TuningLoaders:
    forget_train: DataLoader
    retain_train: DataLoader
    forget_eval: DataLoader
    retain_eval: DataLoader
    mask_train: DataLoader


def _assert_no_test(samples: list[dict[str, Any]]) -> None:
    if any(sample["partition"] == "test" for sample in samples):
        raise RuntimeError("tuning must not access the test partition")


def make_random_labels(
    count: int, target_index: int, seed: int, num_classes: int = 62
) -> np.ndarray:
    """Random wrong labels using the documented (f + rng.integers(1,62)) % 62 rule."""
    rng = np.random.default_rng(seed)
    labels = (target_index + rng.integers(1, num_classes, size=count)) % num_classes
    if np.any(labels == target_index):
        raise RuntimeError("random-label generation produced the forgotten target")
    return labels


def build_tuning_loaders(
    splits: dict[str, Any],
    target_index: int,
    *,
    batch_size: int = 32,
    num_workers: int = 0,
    seed: int = 0,
) -> TuningLoaders:
    """Build train/val loaders only; test partitions are never used.

    The loader construction itself refuses any dataset that would contain a test
    sample, so a tuning caller cannot silently pull test images.
    """
    retained = set(retained_class_ids(62, target_index))
    forget_train = LFWDataset(
        splits, "train", train=True, class_filter={target_index}
    )
    retain_train = LFWDataset(
        splits, "train", train=True, class_filter=retained
    )
    forget_eval = LFWDataset(
        splits, "val", train=False, class_filter={target_index}
    )
    retain_eval = LFWDataset(
        splits, "val", train=False, class_filter=retained
    )

    mask_train = LFWDataset(splits, "train", train=False, class_filter={target_index})
    for dataset in (forget_train, retain_train, forget_eval, retain_eval, mask_train):
        _assert_no_test(list(dataset.samples))

    generator = torch.Generator().manual_seed(seed)
    return TuningLoaders(
        mask_train=DataLoader(
            mask_train,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            generator=torch.Generator().manual_seed(seed),
        ),
        forget_train=DataLoader(
            forget_train,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            generator=generator,
        ),
        retain_train=DataLoader(
            retain_train,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            generator=generator,
        ),
        forget_eval=DataLoader(
            forget_eval,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        ),
        retain_eval=DataLoader(
            retain_eval,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        ),
    )


def load_tuning_splits(path: str | Path | None = None) -> dict[str, Any]:
    return load_splits(path)
