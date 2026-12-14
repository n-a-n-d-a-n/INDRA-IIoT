"""Common dataset loader interface.

Every dataset (synthetic, SWaT, WADI) exposes the same shape of object so the
rest of the pipeline (preprocessing, features, models) never needs to know
which one it's looking at:

    dataset = load_dataset("synthetic")
    dataset.df            # full dataframe (features + timestamp/mode + labels)
    dataset.feature_cols   # columns safe to feed to unsupervised models
    dataset.label_cols     # ground-truth columns, evaluation only
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import pandas as pd

from src.data.validation.schema import feature_columns, LABEL_COLUMNS


@dataclass
class Dataset:
    name: str
    df: pd.DataFrame
    source_path: Optional[str] = None

    @property
    def feature_cols(self) -> List[str]:
        return feature_columns(self.df)

    @property
    def label_cols(self) -> List[str]:
        return [c for c in LABEL_COLUMNS if c in self.df.columns]

    def __len__(self) -> int:
        return len(self.df)


class BaseLoader:
    """Subclass and implement `load()` to return a `Dataset`."""

    name: str = "base"

    def load(self, **kwargs) -> Dataset:
        raise NotImplementedError
