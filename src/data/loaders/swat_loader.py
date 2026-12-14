"""SWaT (Secure Water Treatment) dataset loader.

Loads processed SWaT data from memory-efficient Parquet files.
Exposes the standardized `Dataset` interface:
    dataset = SWaTLoader().load(split="normal") # or split="attack"
    dataset.df            # full dataframe (features + timestamp + is_anomaly)
    dataset.feature_cols  # 51 physical variables (no labels, no timestamp)
    dataset.label_cols    # ['is_anomaly']
"""
from __future__ import annotations

import os
from typing import List, Optional

import pandas as pd

from src.data.loaders.base import BaseLoader, Dataset
from src.data.validation.schema import assert_no_label_leakage


class SWaTLoader(BaseLoader):
    name = "swat"

    def load(
        self,
        split: str = "normal",
        path: Optional[str] = None,
        **kwargs
    ) -> Dataset:
        """Load SWaT dataset from processed Parquet files.

        Args:
            split: 'normal' (for baseline training/validation) or 'attack' (for evaluation).
            path: Optional custom path to Parquet file.
        """
        if path is None:
            if split == "normal":
                path = "data/processed/swat/normal.parquet"
            elif split == "attack":
                path = "data/processed/swat/attack.parquet"
            else:
                raise ValueError(f"Unknown SWaT split: {split!r} (expected 'normal' or 'attack')")

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"SWaT processed Parquet file not found at '{path}'. "
                "Run 'python scripts/convert_raw_to_parquet.py --dataset swat' first."
            )

        df = pd.read_parquet(path)

        # Enforce that labels are never in feature columns
        assert_no_label_leakage([c for c in df.columns if c not in ["timestamp", "is_anomaly"]])

        return Dataset(name=f"swat_{split}", df=df, source_path=path)
