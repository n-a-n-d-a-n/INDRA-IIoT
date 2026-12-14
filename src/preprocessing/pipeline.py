"""Preprocessing pipeline for INDRA-IIoT.

Handles cleaning, scaling, and preparation of industrial time-series data
for feature engineering and model training. All transformers are fitted on
training data only to prevent data leakage.
"""
from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.data.validation.schema import feature_columns, LABEL_COLUMNS, NON_FEATURE_COLUMNS
from src.utils.config import LoadedConfig


@dataclass
class PreprocessingArtifacts:
    """Container for fitted preprocessing transformers and metadata."""
    imputer: Optional[SimpleImputer] = None
    scaler: Optional[RobustScaler] = None
    feature_names: List[str] = field(default_factory=list)
    feature_stats: Dict[str, Dict[str, float]] = field(default_factory=dict)
    train_size: int = 0
    config_snapshot: Dict[str, Any] = field(default_factory=dict)

    def save(self, path: str) -> None:
        """Save artifacts to disk."""
        os.makedirs(path, exist_ok=True)
        joblib.dump(self, os.path.join(path, "preprocessing_artifacts.joblib"))
        with open(os.path.join(path, "feature_names.json"), "w") as f:
            json.dump(self.feature_names, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "PreprocessingArtifacts":
        """Load artifacts from disk."""
        return joblib.load(os.path.join(path, "preprocessing_artifacts.joblib"))


class TimeSeriesImputer(BaseEstimator, TransformerMixin):
    """Impute missing values in time-series data using forward-fill then median."""

    def __init__(self, strategy: str = "forward_fill"):
        self.strategy = strategy
        self.imputer_ = None
        self.median_values_ = None

    def fit(self, X: pd.DataFrame, y=None) -> "TimeSeriesImputer":
        if self.strategy == "forward_fill":
            # For forward fill, we just compute median as fallback
            self.median_values_ = X.median()
        else:
            self.imputer_ = SimpleImputer(strategy=self.strategy)
            self.imputer_.fit(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        if self.strategy == "forward_fill":
            X = X.ffill()
            # Fill any remaining NaNs at the beginning with median
            X = X.fillna(self.median_values_)
        else:
            X[:] = self.imputer_.transform(X)
        return X


class RobustTimeSeriesScaler(BaseEstimator, TransformerMixin):
    """Robust scaler that handles time-series data appropriately."""

    def __init__(self, with_centering: bool = True, with_scaling: bool = True,
                 quantile_range: Tuple[float, float] = (25.0, 75.0)):
        self.with_centering = with_centering
        self.with_scaling = with_scaling
        self.quantile_range = quantile_range
        self.scaler_ = RobustScaler(with_centering=with_centering,
                                     with_scaling=with_scaling,
                                     quantile_range=quantile_range)

    def fit(self, X: pd.DataFrame, y=None) -> "RobustTimeSeriesScaler":
        self.scaler_.fit(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        scaled = self.scaler_.transform(X)
        return pd.DataFrame(scaled, index=X.index, columns=X.columns)


def split_chronological(df: pd.DataFrame,
                         train_fraction: float = 0.5,
                         val_fraction: float = 0.2,
                         test_fraction: float = 0.3) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split data chronologically into train/val/test sets.

    Args:
        df: DataFrame with timestamp column
        train_fraction: Fraction for training (earliest data)
        val_fraction: Fraction for validation (middle data)
        test_fraction: Fraction for testing (latest data)

    Returns:
        (train_df, val_df, test_df) tuple
    """
    total = len(df)
    train_end = int(total * train_fraction)
    val_end = train_end + int(total * val_fraction)

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    return train_df, val_df, test_df


class PreprocessingPipeline:
    """Full preprocessing pipeline for INDRA-IIoT data."""

    def __init__(self, config: LoadedConfig):
        self.config = config
        self.artifacts = PreprocessingArtifacts()
        self.is_fitted = False

    def fit(self, train_df: pd.DataFrame) -> "PreprocessingPipeline":
        """Fit preprocessing on training data only."""
        feat_cols = feature_columns(train_df)

        # Store feature names
        self.artifacts.feature_names = feat_cols
        self.artifacts.train_size = len(train_df)

        # Extract feature data
        X_train = train_df[feat_cols].copy()

        # Compute feature statistics for later reference
        for col in feat_cols:
            col_data = X_train[col]
            if pd.api.types.is_numeric_dtype(col_data):
                self.artifacts.feature_stats[col] = {
                    "mean": float(col_data.mean()),
                    "std": float(col_data.std()),
                    "min": float(col_data.min()),
                    "max": float(col_data.max()),
                    "missing_fraction": float(col_data.isna().mean()),
                }

        # Fit imputer
        imputer = TimeSeriesImputer(strategy="forward_fill")
        imputer.fit(X_train)
        self.artifacts.imputer = imputer

        # Transform training data to fit scaler
        X_train_imputed = imputer.transform(X_train)

        # Fit scaler
        scaler = RobustTimeSeriesScaler()
        scaler.fit(X_train_imputed)
        self.artifacts.scaler = scaler

        # Store config snapshot
        self.artifacts.config_snapshot = self.config.to_dict()

        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply preprocessing to new data."""
        if not self.is_fitted:
            raise RuntimeError("Pipeline must be fitted before transform")

        feat_cols = self.artifacts.feature_names
        X = df[feat_cols].copy()

        # Impute
        X = self.artifacts.imputer.transform(X)

        # Scale
        X_scaled = self.artifacts.scaler.transform(X)

        # Reconstruct full dataframe with processed features
        out = df.copy()
        out[feat_cols] = X_scaled

        return out

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform training data."""
        return self.fit(train_df).transform(train_df)

    def save(self, path: str) -> None:
        """Save fitted pipeline artifacts."""
        self.artifacts.save(path)

    @classmethod
    def load(cls, path: str, config: LoadedConfig) -> "PreprocessingPipeline":
        """Load fitted pipeline artifacts."""
        pipeline = cls(config)
        pipeline.artifacts = PreprocessingArtifacts.load(path)
        pipeline.is_fitted = True
        return pipeline


def prepare_data_splits(df: pd.DataFrame, config: LoadedConfig
                        ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, PreprocessingArtifacts]:
    """Convenience function: split chronologically and fit preprocessing on train."""
    train_frac = config.get_path("split.train_fraction", 0.5)
    val_frac = config.get_path("split.val_fraction", 0.2)
    test_frac = config.get_path("split.test_fraction", 0.3)

    train_df, val_df, test_df = split_chronological(df, train_frac, val_frac, test_frac)

    pipeline = PreprocessingPipeline(config)
    train_processed = pipeline.fit_transform(train_df)
    val_processed = pipeline.transform(val_df)
    test_processed = pipeline.transform(test_df)

    return train_processed, val_processed, test_processed, pipeline.artifacts