"""Fine-tuning, Random Labeling, and SalUn training from an Original checkpoint."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from forget_me.models.resnet import build_model
from forget_me.unlearning.data import (
    RandomLabelDataset,
    build_tuning_loaders,
    make_random_labels,
)
from forget_me.utils.reproducibility import configure_determinism


def _sync_time(device: str | torch.device) -> float:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def salun_mask(
    model: torch.nn.Module,
    forget_loader: DataLoader,
    *,
    keep: float = 0.5,
    device: str | torch.device = "cpu",
    on_compute: Callable[[float], None] | None = None,
) -> dict[str, torch.Tensor]:
    """Top-k absolute gradient mask over all parameters, head included."""
    model.eval()
    model.zero_grad(set_to_none=True)
    for images, labels, _ in forget_loader:
        images = images.to(device)
        labels = labels.to(device)
        start = _sync_time(device) if on_compute else 0.0
        F.cross_entropy(model(images), labels).backward()
        if on_compute:
            on_compute(_sync_time(device) - start)
    start = _sync_time(device) if on_compute else 0.0
    params = dict(model.named_parameters())
    flat = torch.cat(
        [
            (
                parameter.grad.abs().flatten()
                if parameter.grad is not None
                else torch.zeros_like(parameter).flatten()
            )
            for parameter in params.values()
        ]
    )
    chosen = torch.zeros_like(flat, dtype=torch.bool)
    chosen[torch.topk(flat, int(flat.numel() * keep)).indices] = True
    model.zero_grad(set_to_none=True)
    sizes = [parameter.numel() for parameter in params.values()]
    result = {
        name: mask.view_as(parameter)
        for (name, parameter), mask in zip(params.items(), chosen.split(sizes), strict=True)
    }
    if on_compute:
        on_compute(_sync_time(device) - start)
    return result


def _masked_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    images: torch.Tensor,
    labels: torch.Tensor,
    *,
    mask: dict[str, torch.Tensor] | None,
    theta0: dict[str, torch.Tensor] | None,
) -> None:
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(images), labels)
    loss.backward()
    if mask is not None:
        for name, parameter in model.named_parameters():
            parameter.grad *= mask[name]
    optimizer.step()
    if mask is not None and theta0 is not None:
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                parameter.copy_(torch.where(mask[name], parameter, theta0[name]))


def train_unlearned(
    *,
    method: str,
    original_state: dict[str, torch.Tensor],
    splits: dict[str, Any],
    target_index: int,
    seed: int,
    lr: float,
    epochs: int,
    checkpoint_epochs: set[int] | list[int],
    out_dir: str | Path,
    batch_size: int = 32,
    num_workers: int = 0,
    random_labels: np.ndarray | None = None,
    device: str | torch.device | None = None,
    on_checkpoint: Callable[[int, Path, dict[str, float]], None] | None = None,
) -> list[Path]:
    """Train one unlearning method and save checkpoints at the requested epochs.

    All methods start from the same Original 62-way checkpoint.  Fine-tuning uses
    retain data only; RL/SalUn use forget batches with fixed random labels first,
    then retain batches.  SalUn restricts updates to its mask and restores
    unselected weights exactly after each optimizer step. The optional callback
    receives each closed checkpoint and cumulative synchronized compute times.
    """
    if method not in {"fine_tuning", "rl", "salun"}:
        raise ValueError(f"unknown method {method!r}")
    if device is None:
        if not torch.cuda.is_available():
            raise RuntimeError("Unlearning requires CUDA unless a device is explicitly supplied")
        device = "cuda"
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    checkpoint_epochs = sorted(set(int(epoch) for epoch in checkpoint_epochs))

    configure_determinism(seed, mode="strict")

    model = build_model(62, pretrained=False).to(device)
    model.load_state_dict(original_state)

    loaders = build_tuning_loaders(
        splits,
        target_index,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
    )
    forget_base = loaders.forget_train.dataset
    if random_labels is None:
        random_labels = make_random_labels(len(forget_base), target_index, seed)
    random_labels = np.asarray(random_labels, dtype=np.int64)
    if random_labels.shape != (len(forget_base),):
        raise ValueError("random_labels length must match forget-train size")
    if np.any((random_labels < 0) | (random_labels >= 62) | (random_labels == target_index)):
        raise ValueError("random_labels must be valid wrong classes")
    forget_random = DataLoader(
        RandomLabelDataset(forget_base, random_labels),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=loaders.forget_train.generator,
    )
    retain_loader = loaders.retain_train

    mask: dict[str, torch.Tensor] | None = None
    theta0: dict[str, torch.Tensor] | None = None
    mask_seconds = 0.0
    update_seconds = 0.0

    def count_mask(seconds: float) -> None:
        nonlocal mask_seconds
        mask_seconds += seconds

    if method == "salun":
        # Preserve the CPU RNG used by torchvision augmentations.
        with torch.random.fork_rng(devices=[]):
            mask = salun_mask(
                model,
                loaders.mask_train,
                keep=0.5,
                device=device,
                on_compute=count_mask if on_checkpoint else None,
            )
        theta0 = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=0.9,
        weight_decay=0.0,
    )

    def update(images: torch.Tensor, labels: torch.Tensor) -> None:
        nonlocal update_seconds
        images, labels = images.to(device), labels.to(device)
        start = _sync_time(device) if on_checkpoint else 0.0
        _masked_step(model, optimizer, images, labels, mask=mask, theta0=theta0)
        if on_checkpoint:
            update_seconds += _sync_time(device) - start

    checkpoints: list[Path] = []
    for epoch in range(1, epochs + 1):
        model.train()
        if method != "fine_tuning":
            for images, random_labels_batch, _ in forget_random:
                update(images, random_labels_batch)
        for images, labels, _ in retain_loader:
            update(images, labels)
        if epoch in checkpoint_epochs:
            path = out_path / f"epoch_{epoch:02d}.pt"
            with path.open("xb") as checkpoint:
                torch.save(model.state_dict(), checkpoint)
            checkpoints.append(path)
            if on_checkpoint:
                on_checkpoint(
                    epoch,
                    path,
                    {
                        "mask_seconds": mask_seconds,
                        "update_seconds": update_seconds,
                        "compute_seconds": mask_seconds + update_seconds,
                    },
                )

    return checkpoints
