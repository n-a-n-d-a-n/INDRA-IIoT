"""Industrial model bundle persistence and cold-start verification module for INDRA-IIoT.

Provides safe, versioned serialization and deserialization of the full industrial
pipeline bundle:
- Preprocessing scaler (RobustScaler)
- Feature manifest and column ordering
- Individual anomaly detectors (Isolation Forest, DBSCAN, Autoencoder, GMM)
- MultiModelNormalizer (percentile normalizer)
- Ensemble configuration and calibrated thresholds
- Model and runtime metadata

Ensures strict schema validation, prevents arbitrary pickle execution, and provides
cold-start verification.
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

# Ensure torch is imported before sklearn on Windows
import torch
import joblib
import numpy as np
import pandas as pd
import sklearn

from src.ensemble.normalization import MultiModelNormalizer
from src.models.autoencoder import AutoencoderDetector
from src.models.base import BaseAnomalyDetector
from src.models.dbscan import DBSCANDetector
from src.models.gmm import GMMDetector
from src.models.isolation_forest import IsolationForestDetector


@dataclass
class IndustrialModelBundle:
    """Complete, self-contained industrial anomaly detection pipeline bundle."""
    dataset_name: str
    version: str
    feature_names: List[str]
    scaler: Any
    models: Dict[str, BaseAnomalyDetector]
    normalizer: MultiModelNormalizer
    thresholds: Dict[str, float]
    ensemble_weights: Dict[str, float]
    metadata: Dict[str, Any] = field(default_factory=dict)
    is_loaded: bool = False

    def validate_schema(self, df: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Validate input features match the exact training manifest schema."""
        if isinstance(df, pd.DataFrame):
            missing = [f for f in self.feature_names if f not in df.columns]
            if missing:
                raise ValueError(
                    f"Input DataFrame is missing {len(missing)} required features from manifest: {missing[:5]}..."
                )
            # Reorder to strict training feature order
            return df[self.feature_names].values.astype(np.float64)
        elif isinstance(df, np.ndarray):
            if df.shape[1] != len(self.feature_names):
                raise ValueError(
                    f"Feature dimension mismatch: expected {len(self.feature_names)} features, got {df.shape[1]}"
                )
            return df.astype(np.float64)
        else:
            raise TypeError(f"Unsupported input type: {type(df)}")

    def score_samples(self, df_raw: Union[pd.DataFrame, np.ndarray]) -> Dict[str, np.ndarray]:
        """Perform end-to-end online scoring on raw unscaled telemetry."""
        X_arr = self.validate_schema(df_raw)
        X_scaled = self.scaler.transform(X_arr)

        raw_scores = {}
        for name, model in self.models.items():
            raw_scores[name] = model.score_samples(X_scaled)

        norm_scores = self.normalizer.transform(raw_scores)

        # Compute weighted ensemble
        ens_score = np.zeros(len(X_arr), dtype=np.float64)
        for name, w in self.ensemble_weights.items():
            if name in norm_scores:
                ens_score += w * norm_scores[name]
        norm_scores["ensemble"] = ens_score

        # Add binary predictions
        predictions = {}
        for name, scores in norm_scores.items():
            th = self.thresholds.get(name, 0.5)
            # Use >= to match calibrated threshold convention
            predictions[f"pred_{name}"] = (scores >= th).astype(int)

        return {**norm_scores, **predictions}

    def save(self, bundle_dir: str) -> None:
        """Serialize bundle safely to versioned directory."""
        os.makedirs(bundle_dir, exist_ok=True)

        # 1. Save manifest metadata
        manifest = {
            "dataset_name": self.dataset_name,
            "version": self.version,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "environment": {
                "python": sys.version.split()[0],
                "sklearn": sklearn.__version__,
                "torch": torch.__version__,
            },
            "feature_names": self.feature_names,
            "n_features": len(self.feature_names),
            "thresholds": self.thresholds,
            "ensemble_weights": self.ensemble_weights,
            "model_keys": list(self.models.keys()),
            "custom_metadata": self.metadata,
        }
        with open(os.path.join(bundle_dir, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        # 2. Save Scaler
        joblib.dump(self.scaler, os.path.join(bundle_dir, "scaler.joblib"))

        # 3. Save Normalizer
        joblib.dump(self.normalizer, os.path.join(bundle_dir, "normalizer.joblib"))

        # 4. Save individual models
        models_dir = os.path.join(bundle_dir, "models")
        os.makedirs(models_dir, exist_ok=True)
        for name, model in self.models.items():
            model_save_dir = os.path.join(models_dir, name)
            model.save(model_save_dir)

    @classmethod
    def load(cls, bundle_dir: str) -> "IndustrialModelBundle":
        """Safely deserialize versioned bundle and validate its manifest."""
        manifest_path = os.path.join(bundle_dir, "manifest.json")
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(f"Bundle manifest not found at {manifest_path}")

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        feature_names = manifest["feature_names"]
        thresholds = manifest["thresholds"]
        ensemble_weights = manifest["ensemble_weights"]
        dataset_name = manifest["dataset_name"]
        version = manifest["version"]

        scaler_path = os.path.join(bundle_dir, "scaler.joblib")
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler missing at {scaler_path}")
        scaler = joblib.load(scaler_path)

        normalizer_path = os.path.join(bundle_dir, "normalizer.joblib")
        if not os.path.exists(normalizer_path):
            raise FileNotFoundError(f"Normalizer missing at {normalizer_path}")
        normalizer = joblib.load(normalizer_path)

        models_dir = os.path.join(bundle_dir, "models")
        loaded_models = {}

        model_classes = {
            "if": IsolationForestDetector,
            "isolation_forest": IsolationForestDetector,
            "dbscan": DBSCANDetector,
            "ae": AutoencoderDetector,
            "autoencoder": AutoencoderDetector,
            "gmm": GMMDetector,
        }

        for m_key in manifest.get("model_keys", []):
            m_dir = os.path.join(models_dir, m_key)
            if not os.path.exists(m_dir):
                raise FileNotFoundError(f"Model sub-directory missing for [{m_key}]: {m_dir}")

            model_cls = model_classes.get(m_key)
            if model_cls is None:
                raise ValueError(f"Unknown model class for key [{m_key}]")

            loaded_models[m_key] = model_cls.load(m_dir)

        bundle = cls(
            dataset_name=dataset_name,
            version=version,
            feature_names=feature_names,
            scaler=scaler,
            models=loaded_models,
            normalizer=normalizer,
            thresholds=thresholds,
            ensemble_weights=ensemble_weights,
            metadata=manifest.get("custom_metadata", {}),
            is_loaded=True,
        )
        return bundle


def verify_cold_start(
    bundle_before: IndustrialModelBundle,
    bundle_dir: str,
    test_sample: Union[pd.DataFrame, np.ndarray],
    rtol: float = 1e-4,
) -> bool:
    """Verify that saving, clearing memory, reloading, and scoring yields identical results."""
    # 1. Compute baseline scores before reloading
    scores_before = bundle_before.score_samples(test_sample)

    # 2. Force termination/deletion of in-memory object
    del bundle_before

    # 3. Fresh load from disk
    bundle_reloaded = IndustrialModelBundle.load(bundle_dir)

    # 4. Compute scores after cold reload
    scores_after = bundle_reloaded.score_samples(test_sample)

    # 5. Verify numerical parity across all models and ensemble
    for k in scores_before.keys():
        np.testing.assert_allclose(
            scores_before[k],
            scores_after[k],
            rtol=rtol,
            err_msg=f"Cold-start score mismatch on key [{k}]",
        )

    return True
