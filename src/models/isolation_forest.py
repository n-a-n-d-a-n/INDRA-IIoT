"""Isolation Forest anomaly detector for INDRA-IIoT.

Uses scikit-learn's IsolationForest with configurable parameters.
Returns continuous anomaly scores based on path length / isolation depth.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.models.base import BaseAnomalyDetector, ModelRegistry


class IsolationForestDetector(BaseAnomalyDetector):
    """Isolation Forest for unsupervised anomaly detection.

    Isolation Forest isolates anomalies by randomly selecting features
    and split values. Anomalies are isolated faster (shorter path length)
    than normal points. We convert this to an anomaly score where
    higher = more anomalous.
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        random_state: int = 42,
        n_estimators: int = 200,
        max_samples: Union[str, int] = "auto",
        contamination: Union[str, float] = "auto",
        max_features: float = 1.0,
        bootstrap: bool = False,
        n_jobs: int = -1,
        verbose: int = 0,
    ):
        super().__init__(name="isolation_forest", config=config, random_state=random_state)

        # Store hyperparameters
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.n_jobs = n_jobs
        self.verbose = verbose

        self.model_: Optional[IsolationForest] = None
        self._score_offset = 0.0
        self._score_scale = 1.0

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y=None) -> "IsolationForestDetector":
        X_arr = self._prepare_input(X)
        self.set_feature_names(list(X.columns) if isinstance(X, pd.DataFrame) else [f"f{i}" for i in range(X_arr.shape[1])])

        self.model_ = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            contamination=self.contamination,
            max_features=self.max_features,
            bootstrap=self.bootstrap,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
            verbose=self.verbose,
        )

        self.model_.fit(X_arr)

        # Calibrate scores on training data to [0, 1] range approximately
        train_scores = self._raw_scores(X_arr)
        self._score_offset = float(np.percentile(train_scores, 1))
        self._score_scale = float(np.percentile(train_scores, 99) - self._score_offset + 1e-8)

        self._training_stats = {
            "n_training_samples": len(X_arr),
            "n_features": X_arr.shape[1],
            "train_score_mean": float(train_scores.mean()),
            "train_score_std": float(train_scores.std()),
            "train_score_min": float(train_scores.min()),
            "train_score_max": float(train_scores.max()),
            "score_offset": self._score_offset,
            "score_scale": self._score_scale,
        }

        self.is_fitted = True
        return self

    def _raw_scores(self, X: np.ndarray) -> np.ndarray:
        """Get raw decision function scores (negative = anomaly in sklearn)."""
        # decision_function returns negative for anomalies, positive for normal
        # We negate so higher = more anomalous
        return -self.model_.decision_function(X)

    def score_samples(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Return normalized anomaly scores in approximately [0, 1] range."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before scoring")

        X_arr = self._prepare_input(X)
        raw_scores = self._raw_scores(X_arr)

        # Normalize to [0, 1] using training statistics
        normalized = (raw_scores - self._score_offset) / self._score_scale
        return np.clip(normalized, 0.0, 1.0)

    def _default_threshold(self) -> float:
        # Use 95th percentile of training scores as default threshold
        return 0.95

    def predict(self, X: Union[pd.DataFrame, np.ndarray], threshold: float = None) -> np.ndarray:
        scores = self.score_samples(X)
        if threshold is None:
            threshold = self._default_threshold()
        return (scores > threshold).astype(int)

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        joblib.dump(self.model_, os.path.join(path, "isolation_forest_model.joblib"))
        meta = {
            "name": self.name,
            "config": self.config,
            "random_state": self.random_state,
            "feature_names": self.feature_names,
            "training_stats": self._training_stats,
            "score_offset": self._score_offset,
            "score_scale": self._score_scale,
            "hyperparameters": {
                "n_estimators": self.n_estimators,
                "max_samples": self.max_samples,
                "contamination": self.contamination,
                "max_features": self.max_features,
                "bootstrap": self.bootstrap,
            },
        }
        with open(os.path.join(path, "isolation_forest_meta.json"), "w") as f:
            json.dump(meta, f, indent=2, default=str)

    @classmethod
    def load(cls, path: str) -> "IsolationForestDetector":
        model = cls()
        model.model_ = joblib.load(os.path.join(path, "isolation_forest_model.joblib"))
        with open(os.path.join(path, "isolation_forest_meta.json"), "r") as f:
            meta = json.load(f)

        model.name = meta["name"]
        model.config = meta["config"]
        model.random_state = meta["random_state"]
        model.feature_names = meta["feature_names"]
        model._training_stats = meta["training_stats"]
        model._score_offset = meta["score_offset"]
        model._score_scale = meta["score_scale"]
        model.is_fitted = True

        # Restore hyperparameters
        hp = meta["hyperparameters"]
        model.n_estimators = hp["n_estimators"]
        model.max_samples = hp["max_samples"]
        model.contamination = hp["contamination"]
        model.max_features = hp["max_features"]
        model.bootstrap = hp["bootstrap"]

        return model


# Register the model
ModelRegistry.register("isolation_forest", IsolationForestDetector)