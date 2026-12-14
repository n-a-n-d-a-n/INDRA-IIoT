"""Gaussian Mixture Model anomaly detector for INDRA-IIoT.

Fits a GMM on normal training data. Anomaly score is based on negative
log-likelihood: lower probability under the learned normal distribution
= higher anomaly score.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.models.base import BaseAnomalyDetector, ModelRegistry


class GMMDetector(BaseAnomalyDetector):
    """Gaussian Mixture Model for unsupervised anomaly detection.

    Fits a mixture of Gaussians to the normal training data. The
    anomaly score is the negative log-likelihood of each sample under
    the fitted model (higher = more anomalous).
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        random_state: int = 42,
        n_components: int = 4,
        covariance_type: str = "diag",
        max_iter: int = 200,
        n_init: int = 3,
        init_params: str = "kmeans",
        tol: float = 1e-3,
    ):
        super().__init__(name="gmm", config=config, random_state=random_state)

        self.n_components = n_components
        self.covariance_type = covariance_type
        self.max_iter = max_iter
        self.n_init = n_init
        self.init_params = init_params
        self.tol = tol

        self.gmm_: Optional[GaussianMixture] = None
        self.scaler_: Optional[StandardScaler] = None
        self._score_stats: Dict[str, float] = {}

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y=None) -> "GMMDetector":
        X_arr = self._prepare_input(X)
        self.set_feature_names(list(X.columns) if isinstance(X, pd.DataFrame) else [f"f{i}" for i in range(X_arr.shape[1])])

        # Standardize features
        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X_arr)

        # Fit GMM
        self.gmm_ = GaussianMixture(
            n_components=self.n_components,
            covariance_type=self.covariance_type,
            max_iter=self.max_iter,
            n_init=self.n_init,
            init_params=self.init_params,
            tol=self.tol,
            random_state=self.random_state,
        )
        self.gmm_.fit(X_scaled)

        # Compute score statistics on training data
        train_log_likelihood = self.gmm_.score_samples(X_scaled)
        train_scores = -train_log_likelihood  # Higher = more anomalous

        self._score_stats = {
            "mean": float(train_scores.mean()),
            "std": float(train_scores.std()),
            "min": float(train_scores.min()),
            "max": float(train_scores.max()),
            "p95": float(np.percentile(train_scores, 95)),
            "p99": float(np.percentile(train_scores, 99)),
            "p1": float(np.percentile(train_scores, 1)),
        }

        self._training_stats = {
            "n_training_samples": len(X_arr),
            "n_features": X_arr.shape[1],
            "n_components": self.n_components,
            "covariance_type": self.covariance_type,
            "converged": self.gmm_.converged_,
            "n_iter": self.gmm_.n_iter_,
            "lower_bound": float(self.gmm_.lower_bound_),
            "score_stats": self._score_stats,
        }

        self.is_fitted = True
        return self

    def _raw_scores(self, X_scaled: np.ndarray) -> np.ndarray:
        """Return negative log-likelihood (higher = more anomalous)."""
        log_likelihood = self.gmm_.score_samples(X_scaled)
        return -log_likelihood

    def score_samples(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Return normalized anomaly scores in [0, 1] range."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before scoring")

        X_arr = self._prepare_input(X)
        X_scaled = self.scaler_.transform(X_arr)
        raw_scores = self._raw_scores(X_scaled)

        # Percentile normalization using training statistics
        p1 = self._score_stats.get("p1", raw_scores.min())
        p99 = self._score_stats.get("p99", raw_scores.max())

        # Handle edge case where p99 == p1
        if p99 <= p1 + 1e-8:
            return np.zeros_like(raw_scores)

        normalized = (raw_scores - p1) / (p99 - p1 + 1e-8)
        return np.clip(normalized, 0.0, 1.0)

    def score_samples_per_component(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Return per-component negative log-likelihood for explainability.

        Returns array of shape (n_samples, n_components).
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before scoring")

        X_arr = self._prepare_input(X)
        X_scaled = self.scaler_.transform(X_arr)

        # Log probability per component
        log_prob = self.gmm_.score_samples(X_scaled)  # This is total log-likelihood
        # For per-component, we need score_samples with return_components=True
        # but sklearn doesn't expose that directly. Use _estimate_log_prob
        log_prob_per_comp = self.gmm_._estimate_log_prob(X_scaled)
        return -log_prob_per_comp  # Negative log prob per component

    def _default_threshold(self) -> float:
        return 0.95

    def predict(self, X: Union[pd.DataFrame, np.ndarray], threshold: float = None) -> np.ndarray:
        scores = self.score_samples(X)
        if threshold is None:
            threshold = self._default_threshold()
        return (scores > threshold).astype(int)

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        joblib.dump(self.gmm_, os.path.join(path, "gmm_model.joblib"))
        joblib.dump(self.scaler_, os.path.join(path, "gmm_scaler.joblib"))

        meta = {
            "name": self.name,
            "config": self.config,
            "random_state": self.random_state,
            "feature_names": self.feature_names,
            "training_stats": self._training_stats,
            "score_stats": self._score_stats,
            "hyperparameters": {
                "n_components": self.n_components,
                "covariance_type": self.covariance_type,
                "max_iter": self.max_iter,
                "n_init": self.n_init,
                "init_params": self.init_params,
                "tol": self.tol,
            },
        }
        with open(os.path.join(path, "gmm_meta.json"), "w") as f:
            json.dump(meta, f, indent=2, default=str)

    @classmethod
    def load(cls, path: str) -> "GMMDetector":
        model = cls()
        model.gmm_ = joblib.load(os.path.join(path, "gmm_model.joblib"))
        model.scaler_ = joblib.load(os.path.join(path, "gmm_scaler.joblib"))

        with open(os.path.join(path, "gmm_meta.json"), "r") as f:
            meta = json.load(f)

        model.name = meta["name"]
        model.config = meta["config"]
        model.random_state = meta["random_state"]
        model.feature_names = meta["feature_names"]
        model._training_stats = meta["training_stats"]
        model._score_stats = meta["score_stats"]
        model.is_fitted = True

        hp = meta["hyperparameters"]
        model.n_components = hp["n_components"]
        model.covariance_type = hp["covariance_type"]
        model.max_iter = hp["max_iter"]
        model.n_init = hp["n_init"]
        model.init_params = hp["init_params"]
        model.tol = hp["tol"]

        return model


# Register the model
ModelRegistry.register("gmm", GMMDetector)