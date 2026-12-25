"""Deterministic-mode configuration, RNG seeding, and notebook wiring."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch

from forget_me.utils.reproducibility import deterministic_flags, set_seed

ROOT = Path(__file__).resolve().parents[1]


def test_configure_determinism_sets_cublas_before_cuda_init() -> None:
    code = (
        "import json, os\n"
        "from forget_me.utils.reproducibility import configure_determinism\n"
        "cfg = configure_determinism(0, mode='strict')\n"
        "print(json.dumps({\n"
        "    'cublas': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),\n"
        "    'cuda_initialized': cfg['cuda_initialized_at_configure'],\n"
        "    'mode': cfg['mode'],\n"
        "}))"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["cublas"] == ":4096:8"
    assert payload["cuda_initialized"] is False  # configured before any CUDA use
    assert payload["mode"] == "strict"


def test_set_seed_seeds_all_four_rngs() -> None:
    calls: dict[str, int] = {}
    with mock.patch.object(random, "seed", lambda s: calls.__setitem__("python", s)), \
         mock.patch.object(np.random, "seed", lambda s: calls.__setitem__("numpy", s)), \
         mock.patch.object(torch, "manual_seed", lambda s: calls.__setitem__("torch_cpu", s)), \
         mock.patch.object(torch.cuda, "is_available", return_value=True), \
         mock.patch.object(
             torch.cuda, "manual_seed_all", lambda s: calls.__setitem__("torch_cuda", s)
         ):
        set_seed(123)
    assert calls == {"python": 123, "numpy": 123, "torch_cpu": 123, "torch_cuda": 123}


def test_set_seed_cpu_sequences_reproducible() -> None:
    def draws() -> tuple[float, float, float]:
        set_seed(7)
        return random.random(), float(np.random.random()), float(torch.rand(1))

    assert draws() == draws()


def test_deterministic_flags_modes() -> None:
    prev_det = torch.backends.cudnn.deterministic
    prev_bench = torch.backends.cudnn.benchmark
    try:
        strict = deterministic_flags(mode="strict")
        assert strict["mode"] == "strict"
        assert strict["warn_only"] is False
        assert torch.are_deterministic_algorithms_enabled() is True
        assert torch.backends.cudnn.deterministic is True
        assert torch.backends.cudnn.benchmark is False

        warn = deterministic_flags(mode="warn_only")
        assert warn["mode"] == "warn_only"
        assert warn["warn_only"] is True

        off = deterministic_flags(mode="off")
        assert off["mode"] == "off"
        assert off["warn_only"] is False
        assert torch.are_deterministic_algorithms_enabled() is False
        assert torch.backends.cudnn.deterministic is False

        with pytest.raises(ValueError):
            deterministic_flags(mode="bogus")
    finally:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = prev_det
        torch.backends.cudnn.benchmark = prev_bench


def test_notebook_configures_determinism_before_cuda() -> None:
    nb = json.loads((ROOT / "notebooks/pilot_colab.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    cublas_idx = next(i for i, t in enumerate(cells) if "CUBLAS_WORKSPACE_CONFIG" in t)
    cuda_idx = next(i for i, t in enumerate(cells) if "torch.cuda.is_available()" in t)
    assert cublas_idx < cuda_idx
    text = "\n".join(cells)
    assert 'DETERMINISM_MODE = "strict"' in text
    assert text.count('"--deterministic-mode", DETERMINISM_MODE') == 3
    assert 'meta["deterministic"]["mode"] == "strict"' in text
    assert 'cublas_workspace_config"] == ":4096:8"' in text