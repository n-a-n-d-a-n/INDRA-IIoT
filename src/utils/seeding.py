"""Central seeding helpers so experiments are reproducible.

Every script that generates data or trains a model should call
`set_global_seed` once at startup and record the seed value in whatever
run metadata / MLflow log it produces.
"""
from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except (ImportError, OSError):
        pass


def make_rng(seed: Optional[int]) -> np.random.Generator:
    """Return a numpy Generator, defaulting to a non-deterministic seed if None."""
    return np.random.default_rng(seed)
