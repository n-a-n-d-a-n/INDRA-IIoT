"""WaDi (WAter DIstribution) dataset loader.

Loads processed WaDi data from memory-efficient Parquet files.
Exposes the standardized `Dataset` interface:
    dataset = WADILoader().load(split="normal") # or split="attack"
    dataset.df            # full dataframe (features + timestamp + is_anomaly)
    dataset.feature_cols  # 127 physical variables (no labels, no timestamp)
    dataset.label_cols    # ['is_anomaly']
"""
from __future__ import annotations

import os
from typing import List, Optional

import pandas as pd

from src.data.loaders.base import BaseLoader, Dataset
from src.data.validation.schema import assert_no_label_leakage


class WADILoader(BaseLoader):
    name = "wadi"

    def load(
        self,
        split: str = "normal",
        path: Optional[str] = None,
        **kwargs
    ) -> Dataset:
        """Load WaDi dataset from processed Parquet files.

        Args:
            split: 'normal' (for baseline training/validation) or 'attack' (for evaluation).
            path: Optional custom path to Parquet file.
        """
        if path is None:
            if split == "normal":
                path = "data/processed/wadi/normal.parquet"
            elif split == "attack":
                path = "data/processed/wadi/attack.parquet"
            else:
                raise ValueError(f"Unknown WaDi split: {split!r} (expected 'normal' or 'attack')")

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"WaDi processed Parquet file not found at '{path}'. "
                "Run 'python scripts/convert_raw_to_parquet.py --dataset wadi' first."
            )

        df = pd.read_parquet(path)

        # Enforce that labels are never in feature columns
        assert_no_label_leakage([c for c in df.columns if c not in ["timestamp", "is_anomaly"]])

        return Dataset(name=f"wadi_{split}", df=df, source_path=path)
