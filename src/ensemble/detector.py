"""Ensemble anomaly detector for INDRA-IIoT.

Combines multiple anomaly detectors through weighted fusion of normalized
scores, with model agreement tracking.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd

from src.models.base import BaseAnomalyDetector, ModelRegistry
from src.ensemble.normalization import MultiModelNormalizer, get_normalizer


@dataclass
class EnsembleResult:
    """Result from ensemble detection."""
    anomaly_score: np.ndarray
    model_scores: Dict[str, np.ndarray]
    model_agreement: np.ndarray  # Count of models above threshold per sample
    individual_predictions: Dict[str, np.ndarray]
    weights: Dict[str, float]


class EnsembleDetector:
    """Ensemble of multiple anomaly detectors.

    Normalizes scores from each detector, then combines via weighted
    average. Also tracks model agreement (how many models flag each sample).
    """

    def __init__(
        self,
        model_configs: Dict[str, Dict[str, Any]],
        weights: Optional[Dict[str, float]] = None,
        normalization_method: str = "percentile",
        normalization_kwargs: Optional[Dict[str, Any]] = None,
        agreement_threshold: float = 0.5,
        random_state: int = 42,
    ):
        """
        Args:
            model_configs: Dict of model_name -> config dict for ModelRegistry.create
            weights: Dict of model_name -> weight (normalized to sum=1)
            normalization_method: Score normalization method
            normalization_kwargs: Extra args for normalizer
            agreement_threshold: Threshold for binary prediction per model
            random_state: Random seed
        """
        self.model_configs = model_configs
        self.weights = weights or {}
        self.normalization_method = normalization_method
        self.normalization_kwargs = normalization_kwargs or {}
        self.agreement_threshold = agreement_threshold
        self.random_state = random_state

        self.models: Dict[str, BaseAnomalyDetector] = {}
        self.normalizer: Optional[MultiModelNormalizer] = None
        self.is_fitted = False
        self.feature_names: List[str] = []

    def _normalize_weights(self) -> Dict[str, float]:
        """Normalize weights to sum to 1."""
        if not self.weights:
            # Equal weights
            n = len(self.model_configs)
            return {name: 1.0 / n for name in self.model_configs}

        total = sum(self.weights.values())
        if total == 0:
            return {name: 1.0 / len(self.weights) for name in self.weights}
        return {name: w / total for name, w in self.weights.items()}

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y=None) -> "EnsembleDetector":
        """Fit all models and normalizer on training data."""
        # Create and fit each model
        for name, config in self.model_configs.items():
            model = ModelRegistry.create(name, config=config, random_state=self.random_state)
            model.fit(X)
            self.models[name] = model

        # Get feature names from first model
        if self.models:
            self.feature_names = list(self.models[list(self.models.keys())[0]].feature_names)

        # Score training data to fit normalizers
        train_scores = {}
        for name, model in self.models.items():
            train_scores[name] = model.score_samples(X)

        # Fit multi-model normalizer
        self.normalizer = MultiModelNormalizer(
            method=self.normalization_method,
            **self.normalization_kwargs,
        )
        self.normalizer.fit(train_scores)

        self.is_fitted = True
        return self

    def score_samples(self, X: Union[pd.DataFrame, np.ndarray]) -> EnsembleResult:
        """Get ensemble anomaly scores and details."""
        if not self.is_fitted:
            raise RuntimeError("Ensemble must be fitted before scoring")

        # Get raw scores from each model
        raw_scores = {}
        for name, model in self.models.items():
            raw_scores[name] = model.score_samples(X)

        # Normalize scores
        norm_scores = self.normalizer.transform(raw_scores)

        # Weighted fusion
        weights = self._normalize_weights()
        ensemble_score = np.zeros(len(X))
        for name, score in norm_scores.items():
            ensemble_score += weights.get(name, 0) * score

        # Model agreement: count how many models exceed their individual thresholds
        agreement = np.zeros(len(X), dtype=int)
        individual_preds = {}
        for name, model in self.models.items():
            threshold = model._default_threshold()
            preds = (norm_scores[name] > threshold).astype(int)
            individual_preds[name] = preds
            agreement += preds

        return EnsembleResult(
            anomaly_score=ensemble_score,
            model_scores=norm_scores,
            model_agreement=agreement,
            individual_predictions=individual_preds,
            weights=weights,
        )

    def predict(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        threshold: float = None,
        min_agreement: int = 1,
    ) -> np.ndarray:
        """Predict binary anomaly labels.

        Args:
            X: Data to predict
            threshold: Ensemble score threshold
            min_agreement: Minimum number of models that must agree
        """
        result = self.score_samples(X)
        if threshold is None:
            threshold = 0.5  # Default ensemble threshold
        score_pred = (result.anomaly_score > threshold).astype(int)
        agreement_pred = (result.model_agreement >= min_agreement).astype(int)
        return score_pred & agreement_pred

    def predict_with_details(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        threshold: float = None,
        min_agreement: int = 1,
    ) -> Dict[str, Any]:
        """Predict with full details for explainability."""
        result = self.score_samples(X)
        if threshold is None:
            threshold = 0.5

        predictions = self.predict(X, threshold, min_agreement)

        return {
            "anomaly_score": result.anomaly_score,
            "predictions": predictions,
            "model_scores": result.model_scores,
            "model_agreement": result.model_agreement,
            "individual_predictions": result.individual_predictions,
            "weights": result.weights,
            "threshold": threshold,
            "min_agreement": min_agreement,
        }

    def save(self, path: str) -> None:
        """Save all models and ensemble config."""
        os.makedirs(path, exist_ok=True)

        # Save each model
        for name, model in self.models.items():
            model.save(os.path.join(path, name))

        # Save ensemble config
        config = {
            "model_configs": self.model_configs,
            "weights": self.weights,
            "normalization_method": self.normalization_method,
            "normalization_kwargs": self.normalization_kwargs,
            "agreement_threshold": self.agreement_threshold,
            "random_state": self.random_state,
            "feature_names": self.feature_names,
            "model_names": list(self.models.keys()),
        }
        with open(os.path.join(path, "ensemble_config.json"), "w") as f:
            json.dump(config, f, indent=2, default=str)

        # Save normalizer
        if self.normalizer:
            joblib.dump(self.normalizer, os.path.join(path, "normalizer.joblib"))

    @classmethod
    def load(cls, path: str) -> "EnsembleDetector":
        """Load ensemble from disk."""
        with open(os.path.join(path, "ensemble_config.json"), "r") as f:
            config = json.load(f)

        ensemble = cls(
            model_configs=config["model_configs"],
            weights=config.get("weights", {}),
            normalization_method=config.get("normalization_method", "percentile"),
            normalization_kwargs=config.get("normalization_kwargs", {}),
            agreement_threshold=config.get("agreement_threshold", 0.5),
            random_state=config.get("random_state", 42),
        )

        # Load each model
        for name in config["model_names"]:
            model_path = os.path.join(path, name)
            model_class = ModelRegistry.get(name)
            ensemble.models[name] = model_class.load(model_path)

        # Load normalizer
        normalizer_path = os.path.join(path, "normalizer.joblib")
        if os.path.exists(normalizer_path):
            ensemble.normalizer = joblib.load(normalizer_path)

        ensemble.feature_names = config.get("feature_names", [])
        ensemble.is_fitted = True
        return ensemble


def create_ensemble_from_config(config: Dict[str, Any], model_names: Optional[List[str]] = None) -> EnsembleDetector:
    """Create ensemble from INDRA-IIoT config dict."""
    models_cfg = config.get_path("models", {})
    ensemble_cfg = config.get_path("ensemble", {})

    available_registered = set(ModelRegistry.list_models())
    candidates = model_names if model_names is not None else ["isolation_forest", "dbscan", "gmm", "autoencoder"]

    model_configs = {}
    for model_name in candidates:
        if model_name in models_cfg and model_name in available_registered:
            model_configs[model_name] = dict(models_cfg[model_name])

    weights = ensemble_cfg.get("weights", {})
    norm_method = config.get_path("score_normalization.method", "percentile")

    return EnsembleDetector(
        model_configs=model_configs,
        weights=weights,
        normalization_method=norm_method,
    )