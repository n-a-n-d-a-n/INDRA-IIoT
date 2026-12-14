"""DBSCAN-based anomaly detector for INDRA-IIoT.

DBSCAN identifies dense regions (normal operation modes) and sparse regions
(anomalies). For streaming inference, we pre-fit DBSCAN on training data
and compute anomaly scores based on distance to nearest cluster/core point.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.models.base import BaseAnomalyDetector, ModelRegistry


class DBSCANDetector(BaseAnomalyDetector):
    """DBSCAN for density-based anomaly detection.

    Fits DBSCAN on training data to identify normal operating regimes
    (clusters). Anomaly score is based on distance to the nearest
    core point / cluster. Points in sparse regions (noise label -1)
    get higher anomaly scores.

    For streaming, we don't re-run DBSCAN on each sample. Instead we
    use the fitted cluster structure and nearest-neighbor search.
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        random_state: int = 42,
        eps: float = 2.5,
        min_samples: int = 10,
        metric: str = "euclidean",
        use_pca: bool = True,
        pca_components: int = 10,
        n_jobs: int = -1,
    ):
        super().__init__(name="dbscan", config=config, random_state=random_state)

        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric
        self.use_pca = use_pca
        self.pca_components = pca_components
        self.n_jobs = n_jobs

        self.dbscan_: Optional[DBSCAN] = None
        self.pca_: Optional[PCA] = None
        self.scaler_: Optional[StandardScaler] = None
        self.core_points_: Optional[np.ndarray] = None
        self.core_labels_: Optional[np.ndarray] = None
        self.nn_: Optional[NearestNeighbors] = None
        self._score_stats: Dict[str, float] = {}

    def _prepare_features(self, X: np.ndarray, fit_transformers: bool = False) -> np.ndarray:
        """Apply scaling and optional PCA."""
        if fit_transformers:
            self.scaler_ = StandardScaler()
            X_scaled = self.scaler_.fit_transform(X)

            if self.use_pca and X_scaled.shape[1] > self.pca_components:
                try:
                    self.pca_ = PCA(n_components=min(self.pca_components, X_scaled.shape[1]), random_state=self.random_state)
                    X_transformed = self.pca_.fit_transform(X_scaled)
                    # Check for NaN/inf
                    if not np.all(np.isfinite(X_transformed)):
                        raise ValueError("PCA produced invalid values")
                    self._use_pca = True
                except Exception:
                    self.pca_ = None
                    self._use_pca = False
                    X_transformed = X_scaled
            else:
                self.pca_ = None
                self._use_pca = False
                X_transformed = X_scaled
        else:
            X_scaled = self.scaler_.transform(X)
            if getattr(self, '_use_pca', False) and self.pca_ is not None:
                X_transformed = self.pca_.transform(X_scaled)
            else:
                X_transformed = X_scaled
        return X_transformed

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y=None) -> "DBSCANDetector":
        X_arr = self._prepare_input(X)
        self.set_feature_names(list(X.columns) if isinstance(X, pd.DataFrame) else [f"f{i}" for i in range(X_arr.shape[1])])

        # Fit preprocessing
        X_proc = self._prepare_features(X_arr, fit_transformers=True)

        # Fit DBSCAN
        self.dbscan_ = DBSCAN(
            eps=self.eps,
            min_samples=self.min_samples,
            metric=self.metric,
            n_jobs=self.n_jobs,
        )
        labels = self.dbscan_.fit_predict(X_proc)

        # Extract core points (non-noise points that are core samples)
        core_mask = np.zeros(len(X_proc), dtype=bool)
        core_mask[self.dbscan_.core_sample_indices_] = True
        self.core_points_ = X_proc[core_mask]
        self.core_labels_ = labels[core_mask]

        # Build nearest neighbors index on core points for fast scoring
        if len(self.core_points_) > 0:
            self.nn_ = NearestNeighbors(
                n_neighbors=min(5, len(self.core_points_)),
                metric=self.metric,
                n_jobs=self.n_jobs,
            )
            self.nn_.fit(self.core_points_)
        else:
            # Fallback: use all points if no core points found
            self.nn_ = NearestNeighbors(n_neighbors=min(5, len(X_proc)), metric=self.metric, n_jobs=self.n_jobs)
            self.nn_.fit(X_proc)
            self.core_points_ = X_proc
            self.core_labels_ = labels

        # Compute score statistics on training data for normalization
        train_scores = self._raw_scores(X_proc)
        self._score_stats = {
            "mean": float(train_scores.mean()),
            "std": float(train_scores.std()),
            "min": float(train_scores.min()),
            "max": float(train_scores.max()),
            "p95": float(np.percentile(train_scores, 95)),
            "p99": float(np.percentile(train_scores, 99)),
        }

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = np.sum(labels == -1)

        self._training_stats = {
            "n_training_samples": len(X_arr),
            "n_features": X_arr.shape[1],
            "n_pca_components": self.pca_components if self.use_pca and X_arr.shape[1] > self.pca_components else X_arr.shape[1],
            "n_clusters": n_clusters,
            "n_noise_points": int(n_noise),
            "noise_fraction": float(n_noise / len(labels)),
            "score_stats": self._score_stats,
        }

        self.is_fitted = True
        return self

    def _raw_scores(self, X_proc: np.ndarray) -> np.ndarray:
        """Compute raw anomaly scores based on distance to nearest core point."""
        if self.nn_ is None or len(self.core_points_) == 0:
            return np.zeros(len(X_proc))

        # Distance to k-th nearest core point
        distances, _ = self.nn_.kneighbors(X_proc, return_distance=True)
        # Use mean distance to k nearest core points as anomaly score
        # Higher distance = more anomalous (in sparse region)
        scores = distances.mean(axis=1)

        # Also consider if point would be labeled as noise by DBSCAN logic
        # (but we don't re-run DBSCAN, just use distance)
        return scores

    def score_samples(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Return normalized anomaly scores in [0, 1] range."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before scoring")

        X_arr = self._prepare_input(X)
        X_proc = self._prepare_features(X_arr, fit_transformers=False)
        raw_scores = self._raw_scores(X_proc)

        # Normalize using training statistics (robust percentile normalization)
        p99 = self._score_stats.get("p99", raw_scores.max())
        p1 = self._score_stats.get("p1", raw_scores.min()) if "p1" in self._score_stats else raw_scores.min()

        # Compute p1 if not stored
        if "p1" not in self._score_stats:
            p1 = float(np.percentile(raw_scores, 1))

        normalized = (raw_scores - p1) / (p99 - p1 + 1e-8)
        return np.clip(normalized, 0.0, 1.0)

    def _default_threshold(self) -> float:
        return 0.95

    def predict(self, X: Union[pd.DataFrame, np.ndarray], threshold: float = None) -> np.ndarray:
        scores = self.score_samples(X)
        if threshold is None:
            threshold = self._default_threshold()
        return (scores > threshold).astype(int)

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        joblib.dump(self.dbscan_, os.path.join(path, "dbscan_model.joblib"))
        joblib.dump(self.scaler_, os.path.join(path, "dbscan_scaler.joblib"))
        if self.pca_ is not None:
            joblib.dump(self.pca_, os.path.join(path, "dbscan_pca.joblib"))
        joblib.dump(self.nn_, os.path.join(path, "dbscan_nn.joblib"))
        np.save(os.path.join(path, "dbscan_core_points.npy"), self.core_points_)
        np.save(os.path.join(path, "dbscan_core_labels.npy"), self.core_labels_)

        meta = {
            "name": self.name,
            "config": self.config,
            "random_state": self.random_state,
            "feature_names": self.feature_names,
            "training_stats": self._training_stats,
            "score_stats": self._score_stats,
            "hyperparameters": {
                "eps": self.eps,
                "min_samples": self.min_samples,
                "metric": self.metric,
                "use_pca": self.use_pca,
                "pca_components": self.pca_components,
            },
        }
        with open(os.path.join(path, "dbscan_meta.json"), "w") as f:
            json.dump(meta, f, indent=2, default=str)

    @classmethod
    def load(cls, path: str) -> "DBSCANDetector":
        model = cls()
        model.dbscan_ = joblib.load(os.path.join(path, "dbscan_model.joblib"))
        model.scaler_ = joblib.load(os.path.join(path, "dbscan_scaler.joblib"))

        pca_path = os.path.join(path, "dbscan_pca.joblib")
        if os.path.exists(pca_path):
            model.pca_ = joblib.load(pca_path)

        model.nn_ = joblib.load(os.path.join(path, "dbscan_nn.joblib"))
        model.core_points_ = np.load(os.path.join(path, "dbscan_core_points.npy"))
        model.core_labels_ = np.load(os.path.join(path, "dbscan_core_labels.npy"))

        with open(os.path.join(path, "dbscan_meta.json"), "r") as f:
            meta = json.load(f)

        model.name = meta["name"]
        model.config = meta["config"]
        model.random_state = meta["random_state"]
        model.feature_names = meta["feature_names"]
        model._training_stats = meta["training_stats"]
        model._score_stats = meta["score_stats"]
        model.is_fitted = True

        hp = meta["hyperparameters"]
        model.eps = hp["eps"]
        model.min_samples = hp["min_samples"]
        model.metric = hp["metric"]
        model.use_pca = hp["use_pca"]
        model.pca_components = hp["pca_components"]

        return model


# Register the model
ModelRegistry.register("dbscan", DBSCANDetector)