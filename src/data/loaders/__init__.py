"""Data loaders module for INDRA-IIoT."""
from __future__ import annotations

from src.data.loaders.base import BaseLoader, Dataset
from src.data.loaders.synthetic_loader import SyntheticLoader, load_dataset
from src.data.loaders.swat_loader import SWaTLoader
from src.data.loaders.wadi_loader import WADILoader

__all__ = [
    "BaseLoader",
    "Dataset",
    "SyntheticLoader",
    "SWaTLoader",
    "WADILoader",
    "load_dataset",
]