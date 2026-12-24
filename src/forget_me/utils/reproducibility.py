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


def deterministic_flags(enable: bool = DETERMINISTIC_ALGO) -> dict[str, bool | str]:
    """CUDA/PyTorch determinism flags. Applies to CUDA only; CPU is already deterministic."""
    return {
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
        "torch_use_deterministic_algorithms": enable,
        "warn_only": True,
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
