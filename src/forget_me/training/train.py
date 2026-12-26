"""Train Original/Retrain runs and write a SPRINTS §4.6 run folder."""

from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Subset

from forget_me.data.dataset import LFWDataset, load_splits
from forget_me.models.resnet import build_model, mapping_tensor, retrain_mapping
from forget_me.utils.config import PATHS
from forget_me.utils.hashing import sha256_file
from forget_me.utils.provenance import git_provenance, require_clean
from forget_me.utils.reproducibility import NUM_WORKERS, configure_determinism


@dataclass
class RunConfig:
    method: str  # "original" | "retrain"
    target_public_id: str | None
    seed: int = 0
    epochs: int = 15
    lr: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 32
    num_workers: int = NUM_WORKERS
    limit: int = 0
    out_root: Path = PATHS.runs
    run_id: str | None = None
    require_clean: bool = False
    deterministic_mode: str = "warn_only"


def _class_weights(dataset, num_classes: int, mapping: dict[int, int] | None) -> torch.Tensor:
    """Normalize inverse frequencies over the classes present in the training subset."""
    if isinstance(dataset, Subset):
        samples = (dataset.dataset.samples[index] for index in dataset.indices)
    else:
        samples = dataset.samples
    counts = np.zeros(num_classes, dtype=np.int64)
    for sample in samples:
        label = sample["class_index"]
        counts[mapping[label] if mapping is not None else label] += 1
    present = counts > 0
    weights = np.zeros(num_classes, dtype=np.float32)
    weights[present] = 1.0 / counts[present]
    weights[present] /= weights[present].mean()
    return torch.from_numpy(weights)


def _metrics(model, loader, device, remap) -> dict:
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for images, labels, _ in loader:
            images = images.to(device)
            labels = labels.to(device)
            if remap is not None:
                labels = remap[labels]
            logits = model(images)
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(labels.cpu().tolist())
    accuracy = float(np.mean(np.array(predictions) == np.array(targets))) if targets else 0.0
    macro_f1 = (
        float(f1_score(targets, predictions, average="macro", zero_division=0)) if targets else 0.0
    )
    return {"accuracy": accuracy, "macro_f1": macro_f1, "n": len(targets)}


def _prepare_run_dir(run_dir: Path) -> None:
    """Create run_dir, refusing to write into a non-empty existing directory."""
    if run_dir.exists() and any(run_dir.iterdir()):
        raise RuntimeError(
            f"refusing to write into non-empty run directory: {run_dir}; "
            "use a fresh --out/--run-id or clear it explicitly"
        )
    run_dir.mkdir(parents=True, exist_ok=True)


def execute_run(cfg: RunConfig) -> Path:
    determinism = configure_determinism(cfg.seed, mode=cfg.deterministic_mode)
    prov = git_provenance()
    if cfg.require_clean:
        require_clean(prov)
    splits = load_splits()
    class_index = {cls["public_id"]: cls["class_index"] for cls in splits["classes"]}
    all_classes = sorted(class_index.values())

    if cfg.method == "original":
        target_class, retained, mapping, num_classes = None, all_classes, None, len(all_classes)
    elif cfg.method == "retrain":
        if cfg.target_public_id is None:
            raise ValueError("retrain requires target_public_id")
        target_class = class_index[cfg.target_public_id]
        retained = [index for index in all_classes if index != target_class]
        mapping = retrain_mapping(len(all_classes), target_class)
        num_classes = len(retained)
    else:
        raise ValueError(f"unknown method {cfg.method!r}")

    retained_set = set(retained)
    train_ds = LFWDataset(splits, "train", train=True, class_filter=retained_set)
    val_ds = LFWDataset(splits, "val", train=False, class_filter=retained_set)
    if cfg.limit:
        train_ds = Subset(train_ds, torch.randperm(len(train_ds))[: cfg.limit].tolist())
        val_ds = Subset(val_ds, torch.randperm(len(val_ds))[: cfg.limit].tolist())

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(num_classes).to(device)

    weights = _class_weights(train_ds, num_classes, mapping).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    remap = mapping_tensor(mapping, len(all_classes)).to(device) if mapping else None

    config = asdict(cfg)
    config["out_root"] = str(cfg.out_root)
    config.pop("run_id", None)  # run label is metadata, not a training hyperparameter
    config_text = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    name = f"{cfg.method}_{cfg.target_public_id or 'all'}_s{cfg.seed}"
    if cfg.run_id:
        name += f"_{cfg.run_id}"
    run_dir = cfg.out_root / f"{name}_{config_hash_text(config_text)}"
    _prepare_run_dir(run_dir)
    (run_dir / "config.yaml").write_text(config_text, encoding="utf-8", newline="\n")

    best_f1, best_state, history = -1.0, None, []
    started = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        for images, labels, _ in train_loader:
            images, labels = images.to(device), labels.to(device)
            if remap is not None:
                labels = remap[labels]
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
        scheduler.step()
        metrics = _metrics(model, val_loader, device, remap)
        history.append({"epoch": epoch, **metrics})
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_state = copy.deepcopy(model.state_dict())

    elapsed = time.time() - started
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), run_dir / "model.pt")

    val_metrics = {
        "best_epoch": int(max(history, key=lambda row: row["macro_f1"])["epoch"])
        if history
        else None,
        "val_accuracy": history[int(np.argmax([row["macro_f1"] for row in history]))]["accuracy"]
        if history
        else 0.0,
        "val_macro_f1": best_f1,
        "history": history,
    }
    (run_dir / "val_metrics.json").write_text(
        json.dumps(val_metrics, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    meta = {
        "method": cfg.method,
        "target_public_id": cfg.target_public_id,
        "seed": cfg.seed,
        "epochs": cfg.epochs,
        "num_classes": num_classes,
        "git_commit": prov["head"],
        "commit_sha": prov["head"],
        "git_branch": prov["branch"],
        "git_status_porcelain": prov["status_porcelain"],
        "git_tracked_diff": prov["tracked_diff"],
        "git_clean": prov["clean"],
        "git_dirty": not prov["clean"],
        "deterministic": determinism,
        "run_id": cfg.run_id,
        "split_sha256": sha256_file(PATHS.splits / "splits.json"),
        "source_checkpoint": None,
        "output_checkpoint": sha256_file(run_dir / "model.pt"),
        "device": device,
        "seconds": round(elapsed, 3),
        "status": "complete",
        "versions": {
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
    }
    (run_dir / "meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return run_dir


def config_hash_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
