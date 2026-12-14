"""Score normalization utilities for INDRA-IIoT.

Different anomaly detectors produce scores on different scales. This module
provides normalization methods to bring all scores to a common [0, 1] range
before ensemble fusion.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd


class ScoreNormalizer(ABC):
    """Base class for score normalizers."""

    @abstractmethod
    def fit(self, scores: np.ndarray) -> "ScoreNormalizer":
        """Fit normalizer on reference scores (e.g., validation set)."""
        pass

    @abstractmethod
    def transform(self, scores: np.ndarray) -> np.ndarray:
        """Normalize scores to [0, 1] range."""
        pass

    def fit_transform(self, scores: np.ndarray) -> np.ndarray:
        return self.fit(scores).transform(scores)


class PercentileNormalizer(ScoreNormalizer):
    """Normalize scores using percentile-based clipping.

    Maps p1 -> 0 and p99 -> 1, clipping outliers.
    """

    def __init__(self, low_percentile: float = 1.0, high_percentile: float = 99.0):
        self.low_percentile = low_percentile
        self.high_percentile = high_percentile
        self.low_val: Optional[float] = None
        self.high_val: Optional[float] = None

    def fit(self, scores: np.ndarray) -> "PercentileNormalizer":
        self.low_val = float(np.percentile(scores, self.low_percentile))
        self.high_val = float(np.percentile(scores, self.high_percentile))
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        if self.low_val is None or self.high_val is None:
            raise RuntimeError("Normalizer must be fitted before transform")

        normalized = (scores - self.low_val) / (self.high_val - self.low_val + 1e-8)
        return np.clip(normalized, 0.0, 1.0)


class RobustScaleNormalizer(ScoreNormalizer):
    """Normalize using robust statistics (median, IQR)."""

    def __init__(self, quantile_range: tuple = (25.0, 75.0)):
        self.quantile_range = quantile_range
        self.median_: Optional[float] = None
        self.iqr_: Optional[float] = None

    def fit(self, scores: np.ndarray) -> "RobustScaleNormalizer":
        self.median_ = float(np.median(scores))
        q1 = np.percentile(scores, self.quantile_range[0])
        q3 = np.percentile(scores, self.quantile_range[1])
        self.iqr_ = float(q3 - q1 + 1e-8)
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        if self.median_ is None or self.iqr_ is None:
            raise RuntimeError("Normalizer must be fitted before transform")

        normalized = (scores - self.median_) / self.iqr_
        # Map to approximate [0, 1] using sigmoid
        return 1.0 / (1.0 + np.exp(-normalized))


class ValidationCalibrationNormalizer(ScoreNormalizer):
    """Calibrate scores using validation set normal data.

    Fits a parametric or non-parametric CDF on validation normal scores
    and maps to p-values. Anomaly score = 1 - CDF(score).
    """

    def __init__(self, method: str = "empirical"):
        """
        Args:
            method: "empirical" (ECDF) or "gaussian" (fit normal dist)
        """
        self.method = method
        self.val_scores_: Optional[np.ndarray] = None
        self.mean_: Optional[float] = None
        self.std_: Optional[float] = None

    def fit(self, scores: np.ndarray) -> "ValidationCalibrationNormalizer":
        """Fit on validation normal scores (no anomalies)."""
        self.val_scores_ = np.sort(scores)
        if self.method == "gaussian":
            self.mean_ = float(scores.mean())
            self.std_ = float(scores.std() + 1e-8)
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        if self.val_scores_ is None:
            raise RuntimeError("Normalizer must be fitted before transform")

        if self.method == "empirical":
            # ECDF: proportion of validation scores <= each score
            # Anomaly score = 1 - CDF (so high score = anomaly)
            from scipy import stats
            # Use percentiles for speed
            ranks = np.searchsorted(self.val_scores_, scores, side="right")
            cdf = ranks / len(self.val_scores_)
            return 1.0 - cdf
        else:
            # Gaussian CDF
            from scipy import stats
            cdf = stats.norm.cdf(scores, loc=self.mean_, scale=self.std_)
            return 1.0 - cdf


class MinMaxNormalizer(ScoreNormalizer):
    """Simple min-max normalization."""

    def __init__(self):
        self.min_val: Optional[float] = None
        self.max_val: Optional[float] = None

    def fit(self, scores: np.ndarray) -> "MinMaxNormalizer":
        self.min_val = float(scores.min())
        self.max_val = float(scores.max())
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        if self.min_val is None or self.max_val is None:
            raise RuntimeError("Normalizer must be fitted before transform")

        normalized = (scores - self.min_val) / (self.max_val - self.min_val + 1e-8)
        return np.clip(normalized, 0.0, 1.0)


def get_normalizer(method: str, **kwargs) -> ScoreNormalizer:
    """Factory function to get normalizer by name."""
    normalizers = {
        "percentile": PercentileNormalizer,
        "robust_scale": RobustScaleNormalizer,
        "validation_calibration": ValidationCalibrationNormalizer,
        "minmax": MinMaxNormalizer,
    }
    if method not in normalizers:
        raise ValueError(f"Unknown normalization method: {method}. Available: {list(normalizers.keys())}")
    return normalizers[method](**kwargs)


class MultiModelNormalizer:
    """Normalizes scores from multiple models using a shared reference.

    Fits one normalizer per model on validation data, then applies
    consistently to all data.
    """

    def __init__(self, method: str = "percentile", **normalizer_kwargs):
        self.method = method
        self.normalizer_kwargs = normalizer_kwargs
        self.normalizers: Dict[str, ScoreNormalizer] = {}
        self.model_names: List[str] = []

    def fit(self, model_scores: Dict[str, np.ndarray]) -> "MultiModelNormalizer":
        """Fit normalizers for each model on their validation scores."""
        self.model_names = list(model_scores.keys())
        for name, scores in model_scores.items():
            normalizer = get_normalizer(self.method, **self.normalizer_kwargs)
            normalizer.fit(scores)
            self.normalizers[name] = normalizer
        return self

    def transform(self, model_scores: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Normalize scores for each model."""
        normalized = {}
        for name, scores in model_scores.items():
            if name in self.normalizers:
                normalized[name] = self.normalizers[name].transform(scores)
            else:
                # Fit on the fly if not seen during fit
                normalizer = get_normalizer(self.method, **self.normalizer_kwargs)
                normalizer.fit(scores)
                self.normalizers[name] = normalizer
                normalized[name] = normalizer.transform(scores)
        return normalized

    def fit_transform(self, model_scores: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        return self.fit(model_scores).transform(model_scores)