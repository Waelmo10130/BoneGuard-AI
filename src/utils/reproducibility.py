"""Deterministic seeding utilities across Python, NumPy, and PyTorch."""

from __future__ import annotations

import logging
import os
import platform
import random
from typing import Any

import torch

logger = logging.getLogger("boneguard.reproducibility")


def set_seed(
    seed: int = 42,
    deterministic: bool = True,
    warn_only: bool = True,
) -> int:
    """Seed Python, NumPy (if available), and PyTorch RNGs for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        logger.debug("NumPy not installed; skipping numpy.random.seed.")

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic

    if hasattr(torch, "use_deterministic_algorithms"):
        try:
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        except TypeError:
            torch.use_deterministic_algorithms(deterministic)

    return seed


def seed_worker(worker_id: int) -> None:
    """Deterministic ``worker_init_fn`` for ``torch.utils.data.DataLoader``."""
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    try:
        import numpy as np

        np.random.seed(worker_seed)
    except ImportError:
        pass


def get_torch_generator(seed: int = 42) -> torch.Generator:
    """Return a seeded ``torch.Generator`` for DataLoader and split reproducibility."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def get_reproducibility_state(seed: int = 42) -> dict[str, Any]:
    """Return environment and determinism metadata for experiment tracking."""
    cudnn_det = getattr(getattr(torch.backends, "cudnn", None), "deterministic", None)
    cudnn_bench = getattr(getattr(torch.backends, "cudnn", None), "benchmark", None)
    det_algos = (
        torch.are_deterministic_algorithms_enabled()
        if hasattr(torch, "are_deterministic_algorithms_enabled")
        else None
    )
    return {
        "seed": seed,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "cudnn_deterministic": cudnn_det,
        "cudnn_benchmark": cudnn_bench,
        "deterministic_algorithms": det_algos,
    }
