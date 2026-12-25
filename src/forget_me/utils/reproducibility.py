"""Deterministic settings and seeding for every train/unlearn run.

Split seed (42) is kept separate from training seeds (0, 1, 2) — never mix them.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch

SPLIT_SEED = 42
TRAINING_SEEDS = (0, 1, 2)

# v2.1/§3.2 settings; any change requires a docs/DEVIATIONS.md entry and affected reruns.
DETERMINISTIC_ALGO = True
NUM_WORKERS = 0


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch. Call immediately before any training/unlearning work."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def deterministic_flags(
    enable: bool = DETERMINISTIC_ALGO, mode: str = "warn_only"
) -> dict[str, bool | str]:
    """Apply and return the CUDA/PyTorch determinism settings.

    mode="warn_only" (default) enables deterministic algorithms and warns for ops
    lacking a deterministic implementation; mode="strict" uses
    torch.use_deterministic_algorithms(True, warn_only=False), so unsupported
    nondeterministic ops fail clearly; mode="off" (or enable=False) disables
    deterministic algorithms and restores default cuDNN settings. cudnn.benchmark
    and cudnn.deterministic are applied when enabling. Bitwise reproducibility is
    not claimed unless verified on the target GPU.
    """
    if mode not in {"warn_only", "strict", "off"}:
        raise ValueError(f"mode must be 'warn_only', 'strict' or 'off', got {mode!r}")
    if not enable:
        mode = "off"
    if mode == "off":
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        return {
            "cudnn_benchmark": True,
            "cudnn_deterministic": False,
            "torch_use_deterministic_algorithms": False,
            "warn_only": False,
            "mode": "off",
        }
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=(mode == "warn_only"))
    return {
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
        "torch_use_deterministic_algorithms": True,
        "warn_only": mode == "warn_only",
        "mode": mode,
    }


def configure_determinism(seed: int, *, mode: str = "warn_only") -> dict[str, object]:
    """Configure determinism before CUDA context initialization.

    Sets CUBLAS_WORKSPACE_CONFIG=:4096:8 (required for deterministic cuBLAS) before
    any CUDA call, seeds Python/NumPy/PyTorch CPU/CUDA RNGs with ``seed``, and
    applies the deterministic-algorithm flags in ``mode``. Returns the applied
    configuration for meta.json. If CUDA is already initialized, the returned
    cuda_initialized_at_configure is True and cuBLAS determinism may not take effect.
    """
    if mode not in {"warn_only", "strict", "off"}:
        raise ValueError(f"mode must be 'warn_only', 'strict' or 'off', got {mode!r}")
    if mode != "off":
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    cuda_initialized = bool(torch.cuda.is_initialized()) if torch.cuda.is_available() else False
    set_seed(seed)
    flags = deterministic_flags(mode=mode)
    return {
        "mode": mode,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cuda_initialized_at_configure": cuda_initialized,
        "deterministic": flags,
    }


def seed_worker(seed: int) -> None:
    """Worker init for DataLoader (num_workers=0 is the project default, kept for portability)."""
    worker_seed = (seed + torch.initial_seed()) % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def configure_thread_env(workers: int = NUM_WORKERS) -> None:
    """Set thread and worker counts before importing/using torch where possible."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    if workers == 0:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
