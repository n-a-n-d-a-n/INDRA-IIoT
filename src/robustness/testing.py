"""Robustness testing module for INDRA-IIoT.

Evaluates detector performance under various perturbations:
- Gaussian noise
- Sensor bias
- Sensor scaling
- Sensor masking/missing
- Gradual manipulation
- Coordinated perturbations
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

from src.models.base import BaseAnomalyDetector
from src.data.validation.schema import feature_columns


@dataclass
class PerturbationResult:
    """Results of a single perturbation experiment."""
    perturbation_name: str
    perturbation_params: Dict[str, Any]
    clean_scores: np.ndarray
    perturbed_scores: np.ndarray
    clean_auc: Optional[float] = None
    perturbed_auc: Optional[float] = None
    auc_degradation: Optional[float] = None
    fpr_increase: Optional[float] = None
    detection_delay_change: Optional[float] = None


@dataclass
class RobustnessReport:
    """Complete robustness evaluation report."""
    detector_name: str
    dataset_name: str
    results: List[PerturbationResult]
    summary: Dict[str, Any]


class PerturbationGenerator:
    """Generates various perturbations for robustness testing."""

    @staticmethod
    def gaussian_noise(
        X: np.ndarray,
        std_factor: float = 1.0,
        feature_indices: Optional[List[int]] = None,
        seed: int = 42,
    ) -> np.ndarray:
        """Add Gaussian noise to features."""
        rng = np.random.default_rng(seed)
        X_pert = X.copy()
        if feature_indices is None:
            feature_indices = list(range(X.shape[1]))
        for idx in feature_indices:
            noise = rng.normal(0, std_factor * (X[:, idx].std() + 1e-8), size=len(X))
            X_pert[:, idx] += noise
        return X_pert

    @staticmethod
    def sensor_bias(
        X: np.ndarray,
        bias_std_factor: float = 2.0,
        feature_indices: Optional[List[int]] = None,
        seed: int = 42,
    ) -> np.ndarray:
        """Add constant bias to selected features."""
        rng = np.random.default_rng(seed)
        X_pert = X.copy()
        if feature_indices is None:
            feature_indices = list(range(X.shape[1]))
        for idx in feature_indices:
            bias = rng.uniform(-bias_std_factor, bias_std_factor) * (X[:, idx].std() + 1e-8)
            X_pert[:, idx] += bias
        return X_pert

    @staticmethod
    def sensor_scaling(
        X: np.ndarray,
        scale_range: Tuple[float, float] = (0.5, 1.5),
        feature_indices: Optional[List[int]] = None,
        seed: int = 42,
    ) -> np.ndarray:
        """Scale sensor readings by a factor."""
        rng = np.random.default_rng(seed)
        X_pert = X.copy()
        if feature_indices is None:
            feature_indices = list(range(X.shape[1]))
        for idx in feature_indices:
            alpha = rng.uniform(*scale_range)
            X_pert[:, idx] *= alpha
        return X_pert

    @staticmethod
    def sensor_masking(
        X: np.ndarray,
        mask_fraction: float = 0.1,
        feature_indices: Optional[List[int]] = None,
        seed: int = 42,
    ) -> np.ndarray:
        """Randomly mask (set to NaN) a fraction of sensor readings."""
        rng = np.random.default_rng(seed)
        X_pert = X.copy().astype(float)
        n_samples, n_features = X.shape

        if feature_indices is None:
            feature_indices = list(range(n_features))

        for idx in feature_indices:
            n_mask = int(n_samples * mask_fraction)
            mask_idx = rng.choice(n_samples, size=n_mask, replace=False)
            X_pert[mask_idx, idx] = np.nan

        return X_pert

    @staticmethod
    def gradual_drift(
        X: np.ndarray,
        drift_rate_per_sample: float = 0.001,
        feature_indices: Optional[List[int]] = None,
        start_idx: int = 0,
        end_idx: Optional[int] = None,
        seed: int = 42,
    ) -> np.ndarray:
        """Add gradual drift to selected features."""
        rng = np.random.default_rng(seed)
        X_pert = X.copy()
        n_samples = X.shape[0]

        if end_idx is None:
            end_idx = n_samples

        if feature_indices is None:
            feature_indices = list(range(X.shape[1]))

        for idx in feature_indices:
            direction = rng.choice([-1, 1])
            drift = np.zeros(n_samples)
            drift[start_idx:end_idx] = np.linspace(0, 1, end_idx - start_idx)
            drift *= direction * drift_rate_per_sample * n_samples * X[:, idx].std()
            X_pert[:, idx] += drift

        return X_pert

    @staticmethod
    def coordinated_perturbation(
        X: np.ndarray,
        feature_groups: List[List[int]],
        magnitude_std_factor: float = 3.0,
        seed: int = 42,
    ) -> np.ndarray:
        """Apply coordinated perturbation to physically related sensor groups."""
        rng = np.random.default_rng(seed)
        X_pert = X.copy()

        for group in feature_groups:
            direction = rng.choice([-1, 1])
            magnitude = rng.uniform(2.0, magnitude_std_factor)
            for idx in group:
                if idx < X.shape[1]:
                    X_pert[:, idx] += direction * magnitude * (X[:, idx].std() + 1e-8)

        return X_pert

    @staticmethod
    def stuck_sensor(
        X: np.ndarray,
        feature_indices: Optional[List[int]] = None,
        start_idx: int = 0,
        end_idx: Optional[int] = None,
        seed: int = 42,
    ) -> np.ndarray:
        """Make sensor readings constant (stuck)."""
        rng = np.random.default_rng(seed)
        X_pert = X.copy()
        n_samples = X.shape[0]

        if end_idx is None:
            end_idx = n_samples

        if feature_indices is None:
            feature_indices = list(range(X.shape[1]))

        for idx in feature_indices:
            stuck_value = X_pert[start_idx, idx]
            X_pert[start_idx:end_idx, idx] = stuck_value

        return X_pert


def evaluate_detector_robustness(
    detector: BaseAnomalyDetector,
    X_test: np.ndarray,
    y_test: np.ndarray,
    perturbations: Dict[str, Dict[str, Any]],
    threshold: Optional[float] = None,
) -> RobustnessReport:
    """Evaluate detector robustness against multiple perturbations.

    Args:
        detector: Fitted anomaly detector
        X_test: Test features
        y_test: Ground truth labels (0=normal, 1=anomaly)
        perturbations: Dict of perturbation_name -> params for PerturbationGenerator
        threshold: Anomaly threshold (uses detector default if None)

    Returns:
        RobustnessReport with all results
    """
    if threshold is None:
        threshold = detector._default_threshold()

    # Clean scores
    clean_scores = detector.score_samples(X_test)
    clean_preds = (clean_scores > threshold).astype(int)

    # Clean AUC
    try:
        clean_auc = float(stats.roc_auc_score(y_test, clean_scores))
    except ValueError:
        clean_auc = None

    results = []

    for pert_name, params in perturbations.items():
        # Generate perturbed data
        if pert_name == "gaussian_noise":
            X_pert = PerturbationGenerator.gaussian_noise(X_test, **params)
        elif pert_name == "sensor_bias":
            X_pert = PerturbationGenerator.sensor_bias(X_test, **params)
        elif pert_name == "sensor_scaling":
            X_pert = PerturbationGenerator.sensor_scaling(X_test, **params)
        elif pert_name == "sensor_masking":
            X_pert = PerturbationGenerator.sensor_masking(X_test, **params)
        elif pert_name == "gradual_drift":
            X_pert = PerturbationGenerator.gradual_drift(X_test, **params)
        elif pert_name == "coordinated_perturbation":
            X_pert = PerturbationGenerator.coordinated_perturbation(X_test, **params)
        elif pert_name == "stuck_sensor":
            X_pert = PerturbationGenerator.stuck_sensor(X_test, **params)
        else:
            warnings.warn(f"Unknown perturbation: {pert_name}")
            continue

        # Score perturbed data
        perturbed_scores = detector.score_samples(X_pert)
        perturbed_preds = (perturbed_scores > threshold).astype(int)

        # Metrics
        try:
            perturbed_auc = float(stats.roc_auc_score(y_test, perturbed_scores))
        except ValueError:
            perturbed_auc = None

        auc_degradation = None
        if clean_auc is not None and perturbed_auc is not None:
            auc_degradation = clean_auc - perturbed_auc

        # FPR increase
        normal_mask = y_test == 0
        clean_fpr = clean_preds[normal_mask].mean() if normal_mask.any() else 0
        pert_fpr = perturbed_preds[normal_mask].mean() if normal_mask.any() else 0
        fpr_increase = pert_fpr - clean_fpr

        results.append(PerturbationResult(
            perturbation_name=pert_name,
            perturbation_params=params,
            clean_scores=clean_scores,
            perturbed_scores=perturbed_scores,
            clean_auc=clean_auc,
            perturbed_auc=perturbed_auc,
            auc_degradation=auc_degradation,
            fpr_increase=fpr_increase,
        ))

    # Summary
    summary = {
        "clean_auc": clean_auc,
        "n_perturbations": len(results),
        "mean_auc_degradation": float(np.mean([r.auc_degradation for r in results if r.auc_degradation is not None])) if results else 0,
        "max_auc_degradation": float(np.max([r.auc_degradation for r in results if r.auc_degradation is not None])) if results else 0,
        "mean_fpr_increase": float(np.mean([r.fpr_increase for r in results if r.fpr_increase is not None])) if results else 0,
    }

    return RobustnessReport(
        detector_name=detector.name,
        dataset_name="test",
        results=results,
        summary=summary,
    )


def run_robustness_suite(
    detectors: Dict[str, BaseAnomalyDetector],
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, RobustnessReport]:
    """Run full robustness suite across multiple detectors."""
    cfg = config or {}

    # Default perturbation configurations
    default_perturbations = {
        "gaussian_noise": {"std_factor": 1.0},
        "sensor_bias": {"bias_std_factor": 2.0},
        "sensor_scaling": {"scale_range": (0.5, 1.5)},
        "sensor_masking": {"mask_fraction": 0.05},
        "gradual_drift": {"drift_rate_per_sample": 0.001},
        "stuck_sensor": {},
    }

    # Override with config
    perturbations = {**default_perturbations, **cfg.get("perturbations", {})}

    reports = {}
    for name, detector in detectors.items():
        print(f"Testing robustness for {name}...")
        report = evaluate_detector_robustness(detector, X_test, y_test, perturbations)
        report.dataset_name = cfg.get("dataset_name", "test")
        reports[name] = report

    return reports


def save_robustness_report(report: RobustnessReport, path: str) -> None:
    """Save robustness report to JSON."""
    data = {
        "detector_name": report.detector_name,
        "dataset_name": report.dataset_name,
        "summary": report.summary,
        "results": [
            {
                "perturbation_name": r.perturbation_name,
                "perturbation_params": r.perturbation_params,
                "clean_auc": r.clean_auc,
                "perturbed_auc": r.perturbed_auc,
                "auc_degradation": r.auc_degradation,
                "fpr_increase": r.fpr_increase,
            }
            for r in report.results
        ],
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)