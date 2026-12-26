"""Sprint 2.2 - model dimensions and the retained-class mapping."""

from __future__ import annotations

import torch
from torch.utils.data import Subset

from forget_me.data.dataset import LFWDataset
from forget_me.models.resnet import build_model, mapping_tensor, retrain_mapping
from forget_me.training.train import _class_weights


def test_class_weights_use_only_selected_samples_and_retrain_mapping():
    samples = [
        {"partition": "train", "class_index": index}
        for index in [0, 0, 0, 2, 2]
    ]
    dataset = LFWDataset({"samples": samples}, "train")
    mapping = retrain_mapping(3, 1)
    weights = _class_weights(dataset, 2, mapping)
    torch.testing.assert_close(weights, torch.tensor([0.8, 1.2]))
    limited = _class_weights(Subset(dataset, [0, 3]), 2, mapping)
    torch.testing.assert_close(limited, torch.ones(2))


def test_original_has_62_outputs_and_retrain_has_61() -> None:
    assert build_model(62, pretrained=False).fc.out_features == 62
    assert build_model(61, pretrained=False).fc.out_features == 61


def test_retrain_mapping_drops_target_and_renumbers() -> None:
    mapping = retrain_mapping(62, 25)
    assert len(mapping) == 61
    assert 25 not in mapping
    for old, new in mapping.items():
        assert new == (old if old < 25 else old - 1)
    assert mapping[0] == 0
    assert mapping[61] == 60


def test_mapping_tensor_is_a_lookup() -> None:
    tensor = mapping_tensor(retrain_mapping(62, 25), 62)
    assert tensor.shape == (62,)
    assert tensor[25].item() == 25  # unused slot for the dropped class
    assert tensor[61].item() == 60


def test_model_forward_shapes() -> None:
    model = build_model(61, pretrained=False)
    model.eval()
    with torch.no_grad():
        logits = model(torch.zeros(2, 3, 224, 224))
    assert logits.shape == (2, 61)
