"""Seeding helpers so that every run can be reproduced from its config."""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int, *, deterministic: bool = False) -> None:
    """Seed Python, NumPy and (if installed) PyTorch.

    Args:
        seed: Non-negative integer seed.
        deterministic: Also ask PyTorch for deterministic kernels. Slower on GPU,
            so it is off by default and only needed when debugging nondeterminism.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - seeds the global RNG used by third-party code
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
