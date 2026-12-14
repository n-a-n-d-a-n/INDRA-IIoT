"""Base interface for all anomaly detection models in INDRA-IIoT.

All models must implement this common interface so the ensemble, evaluation,
and streaming components can treat them uniformly.
"""
from __future__ import annotations

import abc
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


class BaseAnomalyDetector(abc.ABC):
    """Abstract base class for all unsupervised anomaly detectors."""

    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None, random_state: int = 42):
        self.name = name
        self.config = config or {}
        self.random_state = random_state
        self.is_fitted = False
        self.feature_names: List[str] = []
        self._training_stats: Dict[str, Any] = {}

    @abc.abstractmethod
    def fit(self, X: Union[pd.DataFrame, np.ndarray], y=None) -> "BaseAnomalyDetector":
        """Fit the model on normal (training) data.

        Args:
            X: Training data (normal operation only)
            y: Ignored (unsupervised)

        Returns:
            self
        """
        pass

    @abc.abstractmethod
    def score_samples(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Compute anomaly scores for samples.

        Higher scores = more anomalous. Must return 1D array of shape (n_samples,).

        Args:
            X: Data to score

        Returns:
            Anomaly scores (higher = more anomalous)
        """
        pass

    def predict(self, X: Union[pd.DataFrame, np.ndarray], threshold: float = None) -> np.ndarray:
        """Predict binary anomaly labels using a threshold.

        Args:
            X: Data to predict
            threshold: Anomaly score threshold. If None, uses internal default.

        Returns:
            Binary predictions (1 = anomaly, 0 = normal)
        """
        scores = self.score_samples(X)
        if threshold is None:
            threshold = self._default_threshold()
        return (scores > threshold).astype(int)

    def _default_threshold(self) -> float:
        """Default threshold - override in subclasses if needed."""
        return 0.5

    @abc.abstractmethod
    def save(self, path: str) -> None:
        """Save model to disk."""
        pass

    @classmethod
    @abc.abstractmethod
    def load(cls, path: str) -> "BaseAnomalyDetector":
        """Load model from disk."""
        pass

    def get_params(self) -> Dict[str, Any]:
        """Get model parameters for logging/reproducibility."""
        return {
            "name": self.name,
            "config": self.config,
            "random_state": self.random_state,
            "is_fitted": self.is_fitted,
            "n_features": len(self.feature_names),
            "training_stats": self._training_stats,
        }

    def set_feature_names(self, feature_names: List[str]) -> None:
        self.feature_names = list(feature_names)

    def _prepare_input(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Convert input to numpy array, handling feature name validation."""
        if isinstance(X, pd.DataFrame):
            if self.feature_names and list(X.columns) != self.feature_names:
                # Reorder columns to match training
                X = X[self.feature_names]
            return X.values
        elif isinstance(X, np.ndarray):
            if self.feature_names and X.shape[1] != len(self.feature_names):
                raise ValueError(f"Expected {len(self.feature_names)} features, got {X.shape[1]}")
            return X
        else:
            raise TypeError(f"Expected DataFrame or ndarray, got {type(X)}")


class ModelRegistry:
    """Registry for available anomaly detectors."""

    _models: Dict[str, type] = {}

    @classmethod
    def register(cls, name: str, model_class: type) -> None:
        cls._models[name] = model_class

    @classmethod
    def get(cls, name: str) -> type:
        if name not in cls._models:
            raise ValueError(f"Unknown model: {name}. Available: {list(cls._models.keys())}")
        return cls._models[name]

    @classmethod
    def list_models(cls) -> List[str]:
        return list(cls._models.keys())

    @classmethod
    def create(cls, name: str, config: Optional[Dict[str, Any]] = None, **kwargs) -> BaseAnomalyDetector:
        model_class = cls.get(name)
        return model_class(config=config, **kwargs)