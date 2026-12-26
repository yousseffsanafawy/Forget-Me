"""Synthetic checks for the SalUn gradient source and paired training streams."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from forget_me.unlearning import methods
from forget_me.unlearning.data import build_tuning_loaders, make_random_labels


@pytest.fixture
def samples(monkeypatch):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    rows = []
    for partition, label, count in [
        ("train", 25, 4),
        ("train", 7, 6),
        ("val", 25, 2),
        ("val", 7, 1),
        ("probe", 25, 1),
        ("test", 25, 1),
    ]:
        for index in range(count):
            rows.append(
                {
                    "partition": partition,
                    "class_index": label,
                    "path": f"{partition}-{label}-{index}.jpg",
                }
            )

    def image(path):
        name = Path(path).name
        assert name.startswith("train-"), f"unexpected gradient input {name}"
        index = int(Path(path).stem.split("-")[-1])
        pixels = np.random.default_rng(index).integers(0, 256, (224, 224, 3), dtype=np.uint8)
        return Image.fromarray(pixels)

    monkeypatch.setattr(Image, "open", image)
    yield {"samples": rows}
    torch.set_num_threads(threads)


def tiny_model(num_classes, pretrained=False):
    assert not pretrained
    return nn.Sequential(
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.BatchNorm1d(3), nn.Linear(3, num_classes)
    )


def test_mask_membership_and_determinism(samples):
    loaders = build_tuning_loaders(samples, 25, batch_size=2)
    expected = [f"train-25-{i}.jpg" for i in range(4)]
    rng = torch.get_rng_state()
    first = list(loaders.mask_train)
    second = list(loaders.mask_train)
    assert torch.equal(rng, torch.get_rng_state())
    assert [path for _, _, paths in first for path in paths] == expected
    for (images, labels, paths), (again, _, same_paths) in zip(first, second, strict=True):
        assert paths == same_paths
        assert labels.tolist() == [25, 25]
        assert torch.equal(images, again)


def test_salun_and_rl_streams(samples, monkeypatch, tmp_path):
    torch.manual_seed(0)
    original = tiny_model(62).state_dict()
    snapshot = {name: value.clone() for name, value in original.items()}
    labels = make_random_labels(4, 25, 0)
    assert np.all((labels != 25) & (labels >= 0) & (labels < 62))
    monkeypatch.setattr(methods, "build_model", tiny_model)
    compute_mask = methods.salun_mask
    step = methods._masked_step
    masks = []
    batches = []

    def capture_mask(model, loader, **kwargs):
        assert loader.dataset.samples == [
            row
            for row in samples["samples"]
            if row["partition"] == "train" and row["class_index"] == 25
        ]
        mask = compute_mask(model, loader, **kwargs)
        masks.append(mask)
        return mask

    def capture_step(model, optimizer, images, labels, **kwargs):
        batches.append((images.clone(), labels.clone()))
        step(model, optimizer, images, labels, **kwargs)
        if kwargs["mask"] is not None:
            for name, parameter in model.named_parameters():
                frozen = ~kwargs["mask"][name]
                assert torch.equal(parameter[frozen], snapshot[name][frozen])

    monkeypatch.setattr(methods, "salun_mask", capture_mask)
    monkeypatch.setattr(methods, "_masked_step", capture_step)

    def run(method, directory):
        batches.clear()
        paths = methods.train_unlearned(
            method=method,
            original_state=original,
            splits=samples,
            target_index=25,
            seed=0,
            lr=0.01,
            epochs=2,
            checkpoint_epochs=[1, 2],
            batch_size=2,
            random_labels=labels,
            device="cpu",
            out_dir=tmp_path / directory,
        )
        return list(batches), [torch.load(path, weights_only=True) for path in paths]

    rl, rl_states = run("rl", "rl")
    salun, states = run("salun", "masked")
    assert len(rl) == len(salun) == 10
    for (x, y), (other_x, other_y) in zip(rl, salun, strict=True):
        assert torch.equal(x, other_x)
        assert torch.equal(y, other_y)
    for start in (0, 5):
        assert sorted(torch.cat([y for _, y in rl[start : start + 2]]).tolist()) == sorted(labels)
        assert all(y.tolist() == [7, 7] for _, y in rl[start + 2 : start + 5])

    mask = masks[0]
    assert set(mask) == set(dict(tiny_model(62).named_parameters()))
    density = sum(m.sum().item() for m in mask.values()) / sum(m.numel() for m in mask.values())
    assert density == pytest.approx(0.5, abs=0.001)
    assert states[-1]["2.num_batches_tracked"].item() == 10
    assert not torch.equal(states[-1]["2.running_mean"], snapshot["2.running_mean"])
    assert any(not torch.equal(states[-1][name], snapshot[name]) for name in mask)

    for row in samples["samples"]:
        if row["partition"] == "val":
            row["path"] = "changed-" + row["path"]
    run("salun", "changed")
    assert all(torch.equal(mask[name], masks[1][name]) for name in mask)

    def all_ones(model, loader, **kwargs):
        # Simulate extra mask-side RNG use to expose coupling to augmentation.
        torch.rand(20)
        return {name: torch.ones_like(p, dtype=torch.bool) for name, p in model.named_parameters()}

    monkeypatch.setattr(methods, "salun_mask", all_ones)
    _, full_states = run("salun", "full")
    for left, right in zip(rl_states, full_states, strict=True):
        for name in left:
            torch.testing.assert_close(left[name], right[name], rtol=0, atol=1e-6)
    for name in original:
        assert torch.equal(original[name], snapshot[name])


def test_invalid_shared_labels_rejected(samples, monkeypatch, tmp_path):
    monkeypatch.setattr(methods, "build_model", tiny_model)
    with pytest.raises(ValueError, match="wrong classes"):
        methods.train_unlearned(
            method="rl",
            original_state=tiny_model(62).state_dict(),
            splits=samples,
            target_index=25,
            seed=0,
            lr=0.01,
            epochs=1,
            checkpoint_epochs=[1],
            random_labels=np.array([0, 25, 1, 2]),
            device="cpu",
            out_dir=tmp_path,
        )


def test_unlearning_requires_explicit_cpu(samples, monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(methods, "build_model", tiny_model)
    with pytest.raises(RuntimeError, match="CUDA"):
        methods.train_unlearned(
            method="rl",
            original_state=tiny_model(62).state_dict(),
            splits=samples,
            target_index=25,
            seed=0,
            lr=0.01,
            epochs=1,
            checkpoint_epochs=[1],
            out_dir=tmp_path / "run",
        )
    assert not (tmp_path / "run").exists()
