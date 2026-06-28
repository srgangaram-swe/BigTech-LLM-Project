"""Determinism utilities.

Reproducibility is a first-class concern: every run records its seed, and we
seed Python, NumPy, and (if installed) PyTorch from a single call so results
are bit-comparable on the same hardware.
"""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int, deterministic: bool = True) -> int:
    """Seed all relevant RNGs and return the seed.

    Parameters
    ----------
    seed:
        The integer seed.
    deterministic:
        If True, force deterministic cuDNN/cublas behaviour where possible.
        This can slightly slow GPU kernels but makes runs reproducible.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            # cuBLAS workspace config for deterministic matmul on CUDA >= 10.2.
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    except ImportError:  # pragma: no cover - torch is a hard dep but be safe
        pass
    return seed


def new_rng(seed: int) -> np.random.Generator:
    """Return a fresh NumPy ``Generator`` seeded deterministically."""
    return np.random.default_rng(seed)
