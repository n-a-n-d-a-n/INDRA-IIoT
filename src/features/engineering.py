"""Temporal feature engineering for INDRA-IIoT.

Generates rolling statistics, differences, rates of change, and cross-sensor
features from raw multivariate industrial time series. All features maintain
traceability to their source sensors for explainability.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from src.data.validation.schema import feature_columns
from src.utils.config import LoadedConfig


@dataclass
class FeatureMetadata:
    """Tracks the provenance of each engineered feature."""
    # Maps engineered feature name -> (source_sensor, feature_type, params)
    feature_provenance: Dict[str, Tuple[str, str, Dict[str, Any]]] = field(default_factory=dict)
    # Maps source sensor -> list of engineered feature names
    sensor_to_features: Dict[str, List[str]] = field(default_factory=dict)
    # Feature groups by type
    features_by_type: Dict[str, List[str]] = field(default_factory=dict)

    def add_feature(self, feat_name: str, source_sensor: str, feat_type: str, params: Dict[str, Any]):
        self.feature_provenance[feat_name] = (source_sensor, feat_type, params)
        if source_sensor not in self.sensor_to_features:
            self.sensor_to_features[source_sensor] = []
        self.sensor_to_features[source_sensor].append(feat_name)
        if feat_type not in self.features_by_type:
            self.features_by_type[feat_type] = []
        self.features_by_type[feat_type].append(feat_name)

    def get_source_sensor(self, feat_name: str) -> Optional[str]:
        if feat_name in self.feature_provenance:
            return self.feature_provenance[feat_name][0]
        return None

    def get_features_for_sensor(self, sensor: str) -> List[str]:
        return self.sensor_to_features.get(sensor, [])

    def get_features_by_type(self, feat_type: str) -> List[str]:
        return self.features_by_type.get(feat_type, [])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_provenance": {
                k: {"source": v[0], "type": v[1], "params": v[2]}
                for k, v in self.feature_provenance.items()
            },
            "sensor_to_features": self.sensor_to_features,
            "features_by_type": self.features_by_type,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FeatureMetadata":
        meta = cls()
        for k, v in data.get("feature_provenance", {}).items():
            meta.feature_provenance[k] = (v["source"], v["type"], v["params"])
        meta.sensor_to_features = data.get("sensor_to_features", {})
        meta.features_by_type = data.get("features_by_type", {})
        return meta

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "FeatureMetadata":
        with open(path, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)


class TemporalFeatureEngineer:
    """Generates temporal features from industrial time-series data."""

    def __init__(self, config: LoadedConfig):
        self.config = config
        self.feature_cfg = config.get_path("features", {})
        self.window_size = self.feature_cfg.get("window_size", 60)
        self.rolling_windows = self.feature_cfg.get("rolling_windows", [10, 30, 60])
        self.include_cross_sensor = self.feature_cfg.get("include_cross_sensor_features", True)
        self.variance_threshold = self.feature_cfg.get("variance_filter_threshold", 1e-6)
        self.correlation_threshold = self.feature_cfg.get("correlation_filter_threshold", 0.98)

        self.metadata = FeatureMetadata()
        self._fitted = False
        self._selected_features: List[str] = []

    def _rolling_mean(self, series: pd.Series, window: int) -> pd.Series:
        return series.rolling(window=window, min_periods=1).mean()

    def _rolling_std(self, series: pd.Series, window: int) -> pd.Series:
        return series.rolling(window=window, min_periods=1).std()

    def _rolling_min(self, series: pd.Series, window: int) -> pd.Series:
        return series.rolling(window=window, min_periods=1).min()

    def _rolling_max(self, series: pd.Series, window: int) -> pd.Series:
        return series.rolling(window=window, min_periods=1).max()

    def _ewma(self, series: pd.Series, span: int) -> pd.Series:
        return series.ewm(span=span, min_periods=1, adjust=False).mean()

    def _rolling_zscore(self, series: pd.Series, window: int) -> pd.Series:
        mean = self._rolling_mean(series, window)
        std = self._rolling_std(series, window)
        return (series - mean) / (std + 1e-8)

    def _local_volatility(self, series: pd.Series, window: int) -> pd.Series:
        """Rolling standard deviation of first differences."""
        diff = series.diff()
        return diff.rolling(window=window, min_periods=1).std()

    def fit(self, df: pd.DataFrame) -> "TemporalFeatureEngineer":
        """Fit feature engineer on training data (computes feature selection)."""
        feat_cols = feature_columns(df)
        self._generate_features(df[feat_cols], is_fitting=True)
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate features for new data."""
        if not self._fitted:
            warnings.warn("TemporalFeatureEngineer not fitted; fitting on this data.")
            self.fit(df)
        feat_cols = feature_columns(df)
        return self._generate_features(df[feat_cols], is_fitting=False)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform."""
        return self.fit(df).transform(df)

    def _generate_features(self, X: pd.DataFrame, is_fitting: bool) -> pd.DataFrame:
        """Core feature generation logic."""
        n_samples = len(X)
        features_dict = {}

        # Process each sensor column
        for col in X.columns:
            series = X[col]
            if not pd.api.types.is_numeric_dtype(series):
                continue

            # Raw value (identity)
            feat_name = f"{col}_raw"
            features_dict[feat_name] = series.values
            if is_fitting:
                self.metadata.add_feature(feat_name, col, "raw", {})

            # First difference (rate of change per step)
            feat_name = f"{col}_diff1"
            features_dict[feat_name] = series.diff().fillna(0).values
            if is_fitting:
                self.metadata.add_feature(feat_name, col, "diff1", {})

            # Second difference (acceleration)
            feat_name = f"{col}_diff2"
            features_dict[feat_name] = series.diff().diff().fillna(0).values
            if is_fitting:
                self.metadata.add_feature(feat_name, col, "diff2", {})

            # Rolling windows
            for window in self.rolling_windows:
                # Rolling mean
                feat_name = f"{col}_roll_mean_{window}"
                features_dict[feat_name] = self._rolling_mean(series, window).values
                if is_fitting:
                    self.metadata.add_feature(feat_name, col, "roll_mean", {"window": window})

                # Rolling std
                feat_name = f"{col}_roll_std_{window}"
                features_dict[feat_name] = self._rolling_std(series, window).fillna(0).values
                if is_fitting:
                    self.metadata.add_feature(feat_name, col, "roll_std", {"window": window})

                # Rolling min
                feat_name = f"{col}_roll_min_{window}"
                features_dict[feat_name] = self._rolling_min(series, window).values
                if is_fitting:
                    self.metadata.add_feature(feat_name, col, "roll_min", {"window": window})

                # Rolling max
                feat_name = f"{col}_roll_max_{window}"
                features_dict[feat_name] = self._rolling_max(series, window).values
                if is_fitting:
                    self.metadata.add_feature(feat_name, col, "roll_max", {"window": window})

                # Rolling z-score
                feat_name = f"{col}_roll_zscore_{window}"
                features_dict[feat_name] = self._rolling_zscore(series, window).fillna(0).values
                if is_fitting:
                    self.metadata.add_feature(feat_name, col, "roll_zscore", {"window": window})

                # Local volatility (std of differences)
                feat_name = f"{col}_volatility_{window}"
                features_dict[feat_name] = self._local_volatility(series, window).fillna(0).values
                if is_fitting:
                    self.metadata.add_feature(feat_name, col, "volatility", {"window": window})

            # EWMA (exponentially weighted moving average)
            for span in [10, 30, 60]:
                if span <= n_samples:
                    feat_name = f"{col}_ewma_{span}"
                    features_dict[feat_name] = self._ewma(series, span).values
                    if is_fitting:
                        self.metadata.add_feature(feat_name, col, "ewma", {"span": span})

            # Lagged values (t-1, t-5, t-10)
            for lag in [1, 5, 10]:
                if lag < n_samples:
                    feat_name = f"{col}_lag_{lag}"
                    features_dict[feat_name] = series.shift(lag).bfill().fillna(0).values
                    if is_fitting:
                        self.metadata.add_feature(feat_name, col, "lag", {"lag": lag})

        # Cross-sensor features (physically meaningful relationships)
        if self.include_cross_sensor and is_fitting:
            cross_features = self._generate_cross_sensor_features(X)
            features_dict.update(cross_features)

        # Build output DataFrame
        features_df = pd.DataFrame(features_dict, index=X.index)

        # Feature selection (only during fitting)
        if is_fitting:
            features_df = self._select_features(features_df)

        self._selected_features = features_df.columns.tolist()
        return features_df

    def _generate_cross_sensor_features(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Generate physically meaningful cross-sensor features."""
        cross_dict = {}

        # Identify sensor groups by train
        train_sensors = {}
        for col in X.columns:
            parts = col.split("_")
            if len(parts) >= 2 and parts[1][:1].isdigit():
                train_id = parts[1][:3] if len(parts[1]) >= 3 else parts[1][:2]
                # Simplify: group by train number
                train_num = "".join(c for c in parts[1] if c.isdigit())
                if train_num not in train_sensors:
                    train_sensors[train_num] = []
                train_sensors[train_num].append(col)

        # For each train, add cross-sensor features
        for train_num, sensors in train_sensors.items():
            # Flow-Pressure ratio
            fit_cols = [c for c in sensors if c.startswith("FIT_")]
            pit_cols = [c for c in sensors if c.startswith("PIT_")]

            for fit in fit_cols:
                for pit in pit_cols:
                    # Flow-to-pressure ratio
                    feat_name = f"{fit}_div_{pit}"
                    with np.errstate(divide="ignore", invalid="ignore"):
                        ratio = X[fit] / (X[pit] + 1e-8)
                    cross_dict[feat_name] = ratio.replace([np.inf, -np.inf], 0).fillna(0).values
                    self.metadata.add_feature(feat_name, f"{fit},{pit}", "ratio", {})

                    # Flow-pressure difference (scaled)
                    feat_name = f"{fit}_minus_{pit}"
                    diff = X[fit] - X[pit]
                    cross_dict[feat_name] = diff.values
                    self.metadata.add_feature(feat_name, f"{fit},{pit}", "difference", {})

            # Level-Flow relationship
            lit_cols = [c for c in sensors if c.startswith("LIT_")]
            for lit in lit_cols:
                for fit in fit_cols:
                    feat_name = f"{lit}_div_{fit}"
                    with np.errstate(divide="ignore", invalid="ignore"):
                        ratio = X[lit] / (X[fit] + 1e-8)
                    cross_dict[feat_name] = ratio.replace([np.inf, -np.inf], 0).fillna(0).values
                    self.metadata.add_feature(feat_name, f"{lit},{fit}", "ratio", {})

            # Dosing-Flow relationship
            ait_dosing = [c for c in sensors if c.startswith("AIT_") and c.endswith("01")]
            for fit in fit_cols:
                for ait in ait_dosing:
                    feat_name = f"{ait}_div_{fit}"
                    with np.errstate(divide="ignore", invalid="ignore"):
                        ratio = X[ait] / (X[fit] + 1e-8)
                    cross_dict[feat_name] = ratio.replace([np.inf, -np.inf], 0).fillna(0).values
                    self.metadata.add_feature(feat_name, f"{ait},{fit}", "ratio", {})

        return cross_dict

    def _select_features(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Remove low-variance and highly correlated features."""
        # Variance filter
        variances = features_df.var()
        keep_var = variances[variances > self.variance_threshold].index.tolist()
        if len(keep_var) < len(features_df.columns):
            dropped = set(features_df.columns) - set(keep_var)
            # Don't drop raw features even if low variance (they're the base)
            for d in list(dropped):
                if d.endswith("_raw"):
                    keep_var.append(d)
            features_df = features_df[keep_var]

        # Correlation filter
        if len(features_df.columns) > 1:
            corr_matrix = features_df.corr().abs()
            upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            to_drop = [column for column in upper.columns if any(upper[column] > self.correlation_threshold)]
            # Protect raw features
            to_drop = [c for c in to_drop if not c.endswith("_raw")]
            if to_drop:
                features_df = features_df.drop(columns=to_drop)

        return features_df

    def get_feature_names(self) -> List[str]:
        return self._selected_features

    def get_metadata(self) -> FeatureMetadata:
        return self.metadata

    def save(self, path: str) -> None:
        """Save feature engineer state."""
        import joblib
        joblib.dump(self, path)
        self.metadata.save(path.replace(".joblib", "_metadata.json"))

    @classmethod
    def load(cls, path: str, config: LoadedConfig) -> "TemporalFeatureEngineer":
        """Load fitted feature engineer."""
        import joblib
        obj = joblib.load(path)
        obj.config = config
        obj.metadata = FeatureMetadata.load(path.replace(".joblib", "_metadata.json"))
        return obj


def get_feature_groups(metadata: FeatureMetadata) -> Dict[str, List[str]]:
    """Group features by their type for model-specific processing."""
    return metadata.features_by_type.copy()