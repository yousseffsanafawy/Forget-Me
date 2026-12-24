"""ResNet-18 classifier and the retained-class mapping for a retrained reference."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models as tvm


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = tvm.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def retrain_mapping(num_classes: int, target_class: int) -> dict[int, int]:
    """new = old if old < target else old - 1, dropping the target class."""
    if not 0 <= target_class < num_classes:
        raise ValueError(f"target class {target_class} out of range 0..{num_classes - 1}")
    return {
        old: (old if old < target_class else old - 1)
        for old in range(num_classes)
        if old != target_class
    }


def mapping_tensor(mapping: dict[int, int], num_classes: int) -> torch.Tensor:
    return torch.tensor(
        [mapping.get(index, index) for index in range(num_classes)], dtype=torch.long
    )
