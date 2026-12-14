"""Loader for the locally-generated synthetic dataset.

If the parquet file doesn't exist yet, this raises a clear error pointing at
the generator command rather than failing with a confusing IO traceback.
"""
from __future__ import annotations

import os

import pandas as pd

from src.data.loaders.base import BaseLoader, Dataset


class SyntheticLoader(BaseLoader):
    name = "synthetic"

    def load(self, path: str = "data/raw/synthetic/synthetic_dataset.parquet", **kwargs) -> Dataset:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Synthetic dataset not found at {path}. Generate it first with:\n"
                "  python -m src.data.generator.generate "
                "--config configs/default.yaml configs/synthetic.yaml --out data/raw/synthetic/"
            )
        df = pd.read_parquet(path)
        return Dataset(name=self.name, df=df, source_path=path)


def load_dataset(name: str, **kwargs) -> Dataset:
    """Factory matching the interface described in the master spec:
        dataset = load_dataset("synthetic")
        dataset = load_dataset("swat")
        dataset = load_dataset("wadi")
    """
    if name == "synthetic":
        return SyntheticLoader().load(**kwargs)
    if name == "swat":
        from src.data.loaders.swat_loader import SWaTLoader

        return SWaTLoader().load(**kwargs)
    if name == "wadi":
        from src.data.loaders.wadi_loader import WADILoader

        return WADILoader().load(**kwargs)
    raise ValueError(f"Unknown dataset name: {name!r} (expected synthetic, swat, or wadi)")
