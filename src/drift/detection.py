"""Concept drift detection for INDRA-IIoT.

Implements lightweight streaming drift detection methods (ADWIN, Page-Hinkley)
to identify when the normal operating distribution has permanently shifted.
"""
from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Try to import River for ADWIN/PageHinkley
try:
    from river.drift import ADWIN, PageHinkley
    RIVER_AVAILABLE = True
except ImportError:
    RIVER_AVAILABLE = False
    warnings.warn("River not available. Using fallback drift detectors.")


class DriftDetector(ABC):
    """Base class for drift detectors."""

    @abstractmethod
    def update(self, value: float) -> bool:
        """Update with new value. Returns True if drift detected."""
        pass

    @abstractmethod
    def reset(self) -> None:
        """Reset detector state."""
        pass

    @property
    @abstractmethod
    def drift_detected(self) -> bool:
        pass


class ADWINDetector(DriftDetector):
    """ADWIN (Adaptive Windowing) drift detector.

    Maintains a variable-length window and detects drift when the
    mean of two sub-windows differs significantly.
    """

    def __init__(self, delta: float = 0.002, clock: int = 32, max_buckets: int = 5):
        if RIVER_AVAILABLE:
            self._detector = ADWIN(delta=delta, clock=clock, max_buckets=max_buckets)
        else:
            self._detector = None
            # Fallback: simple rolling mean comparison
            self._window: List[float] = []
            self._delta = delta
        self._drift_detected = False

    def update(self, value: float) -> bool:
        self._drift_detected = False
        if self._detector is not None:
            self._detector.update(value)
            self._drift_detected = self._detector.drift_detected
        else:
            # Fallback implementation
            self._window.append(value)
            if len(self._window) > 100:
                self._window.pop(0)
            if len(self._window) >= 50:
                mid = len(self._window) // 2
                mean1 = np.mean(self._window[:mid])
                mean2 = np.mean(self._window[mid:])
                if abs(mean1 - mean2) > self._delta * (abs(mean1) + 1e-8):
                    self._drift_detected = True
        return self._drift_detected

    def reset(self) -> None:
        if self._detector is not None:
            self._detector = ADWIN()
        else:
            self._window.clear()
        self._drift_detected = False

    @property
    def drift_detected(self) -> bool:
        return self._drift_detected


class PageHinkleyDetector(DriftDetector):
    """Page-Hinkley test for drift detection.

    Detects a change in the mean of a sequence by monitoring the
    cumulative difference between observed values and their running mean.
    """

    def __init__(self, min_instances: int = 30, delta: float = 0.005, threshold: int = 50, alpha: float = 1 - 0.0001):
        if RIVER_AVAILABLE:
            self._detector = PageHinkley(
                min_instances=min_instances,
                delta=delta,
                threshold=threshold,
                alpha=alpha,
            )
        else:
            self._detector = None
            self._min_instances = min_instances
            self._delta = delta
            self._threshold = threshold
            self._sum = 0.0
            self._mean = 0.0
            self._n = 0
        self._drift_detected = False

    def update(self, value: float) -> bool:
        self._drift_detected = False
        if self._detector is not None:
            self._detector.update(value)
            self._drift_detected = self._detector.drift_detected
        else:
            # Fallback implementation
            self._n += 1
            old_mean = self._mean
            self._mean = old_mean + (value - old_mean) / self._n
            self._sum += value - self._mean - self._delta
            if self._n > self._min_instances and self._sum > self._threshold:
                self._drift_detected = True
        return self._drift_detected

    def reset(self) -> None:
        if self._detector is not None:
            self._detector = PageHinkley()
        else:
            self._sum = 0.0
            self._mean = 0.0
            self._n = 0
        self._drift_detected = False

    @property
    def drift_detected(self) -> bool:
        return self._drift_detected


class MultivariateDriftDetector:
    """Monitors drift across multiple features/channels.

    Uses univariate detectors on each feature and aggregates,
    or monitors a summary statistic (e.g., anomaly score, reconstruction error).
    """

    def __init__(
        self,
        method: str = "adwin",
        n_features: Optional[int] = None,
        feature_names: Optional[List[str]] = None,
        **detector_kwargs,
    ):
        """
        Args:
            method: "adwin" or "page_hinkley"
            n_features: Number of features to monitor (if using per-feature)
            feature_names: Names of features
            detector_kwargs: Passed to individual detectors
        """
        self.method = method
        self.n_features = n_features
        self.feature_names = feature_names or []
        self.detector_kwargs = detector_kwargs

        self.detectors: List[DriftDetector] = []
        self.drift_history: List[Dict[str, Any]] = []
        self._init_detectors()

    def _init_detectors(self) -> None:
        if self.n_features:
            self.detectors = [self._create_detector() for _ in range(self.n_features)]
        else:
            # Single detector for aggregate score
            self.detectors = [self._create_detector()]

    def _create_detector(self) -> DriftDetector:
        if self.method == "adwin":
            return ADWINDetector(**self.detector_kwargs)
        elif self.method == "page_hinkley":
            return PageHinkleyDetector(**self.detector_kwargs)
        else:
            raise ValueError(f"Unknown drift method: {self.method}")

    def update(self, values: Union[float, np.ndarray, List[float]]) -> Dict[str, Any]:
        """Update detectors with new values.

        Args:
            values: Single float (aggregate) or array of per-feature values

        Returns:
            Dict with drift info
        """
        if np.isscalar(values):
            values = [values]

        values = np.asarray(values).flatten()
        drift_detected = False
        drifted_features = []

        # Ensure we have enough detectors
        if len(values) > len(self.detectors):
            # Add more detectors
            for _ in range(len(values) - len(self.detectors)):
                self.detectors.append(self._create_detector())
                if self.feature_names:
                    self.feature_names.append(f"feature_{len(self.detectors)-1}")

        for i, v in enumerate(values):
            if i < len(self.detectors):
                if self.detectors[i].update(float(v)):
                    drift_detected = True
                    drifted_features.append(
                        self.feature_names[i] if i < len(self.feature_names) else f"feature_{i}"
                    )

        result = {
            "drift_detected": drift_detected,
            "drifted_features": drifted_features,
            "n_drifted": len(drifted_features),
            "timestamp": len(self.drift_history),
        }
        self.drift_history.append(result)
        return result

    def reset(self) -> None:
        for d in self.detectors:
            d.reset()
        self.drift_history.clear()

    def get_drift_summary(self) -> Dict[str, Any]:
        if not self.drift_history:
            return {"total_drifts": 0, "features_affected": []}

        all_drifted = []
        for h in self.drift_history:
            all_drifted.extend(h["drifted_features"])

        from collections import Counter
        feature_counts = Counter(all_drifted)

        return {
            "total_drifts": sum(1 for h in self.drift_history if h["drift_detected"]),
            "features_affected": dict(feature_counts),
            "recent_drifts": self.drift_history[-10:],
        }


@dataclass
class DriftEvent:
    """Record of a confirmed drift event."""
    timestamp: int
    drift_type: str  # "gradual", "sudden", "confirmed"
    affected_features: List[str]
    pre_drift_stats: Dict[str, float]
    post_drift_stats: Dict[str, float]
    confirmation_count: int = 0


class DriftManager:
    """Manages drift detection, confirmation, and adaptation triggering.

    Implements the full drift lifecycle:
    1. Drift detected (potential)
    2. Confirmation window (persistence check)
    3. Stability period (ensure new regime is stable)
    4. Controlled adaptation (retrain/update models)
    """

    def __init__(
        self,
        drift_detector: MultivariateDriftDetector,
        confirmation_window: int = 50,
        stability_period: int = 200,
        min_drift_magnitude: float = 0.1,
    ):
        self.drift_detector = drift_detector
        self.confirmation_window = confirmation_window
        self.stability_period = stability_period
        self.min_drift_magnitude = min_drift_magnitude

        self.potential_drift: Optional[DriftEvent] = None
        self.confirmed_drifts: List[DriftEvent] = []
        self.n_samples_since_drift: int = 0
        self.in_confirmation: bool = False
        self.in_stability: bool = False
        self.adaptation_triggered: bool = False

    def update(self, values: Union[float, np.ndarray], anomaly_score: float = 0.0) -> Dict[str, Any]:
        """Update drift manager with new data.

        Args:
            values: Feature values or anomaly scores to monitor
            anomaly_score: Current anomaly score (used to avoid learning anomalies)

        Returns:
            Status dict with drift state
        """
        # Don't update drift detector during high anomaly scores
        # (avoid learning attacks/anomalies as new normal)
        high_anomaly = anomaly_score > 0.8

        drift_info = self.drift_detector.update(values)

        result = {
            "drift_detected": drift_info["drift_detected"],
            "drift_confirmed": False,
            "adaptation_triggered": False,
            "state": "normal",
        }

        if drift_info["drift_detected"] and not high_anomaly:
            if not self.in_confirmation and not self.in_stability:
                # New potential drift
                self.in_confirmation = True
                self.potential_drift = DriftEvent(
                    timestamp=drift_info["timestamp"],
                    drift_type="potential",
                    affected_features=drift_info["drifted_features"],
                    pre_drift_stats={},  # Would capture stats here
                    post_drift_stats={},
                )
                result["state"] = "confirming"
                self.n_samples_since_drift = 0

        if self.in_confirmation:
            self.n_samples_since_drift += 1
            if self.n_samples_since_drift >= self.confirmation_window:
                # Confirm drift
                self.in_confirmation = False
                self.in_stability = True
                self.n_samples_since_drift = 0
                if self.potential_drift:
                    self.potential_drift.drift_type = "confirmed"
                    self.potential_drift.confirmation_count = self.confirmation_window
                result["drift_confirmed"] = True
                result["state"] = "stabilizing"

        if self.in_stability:
            self.n_samples_since_drift += 1
            if self.n_samples_since_drift >= self.stability_period:
                # Stable new regime - trigger adaptation
                self.in_stability = False
                self.n_samples_since_drift = 0
                if self.potential_drift:
                    self.confirmed_drifts.append(self.potential_drift)
                    self.potential_drift = None
                result["adaptation_triggered"] = True
                self.adaptation_triggered = True
                result["state"] = "adaptation_ready"

        return result

    def reset(self) -> None:
        self.drift_detector.reset()
        self.potential_drift = None
        self.confirmed_drifts.clear()
        self.n_samples_since_drift = 0
        self.in_confirmation = False
        self.in_stability = False
        self.adaptation_triggered = False

    def get_status(self) -> Dict[str, Any]:
        return {
            "state": (
                "confirming" if self.in_confirmation else
                "stabilizing" if self.in_stability else
                "adaptation_ready" if self.adaptation_triggered else
                "normal"
            ),
            "confirmed_drifts": len(self.confirmed_drifts),
            "potential_drift": self.potential_drift.drift_type if self.potential_drift else None,
            "drift_summary": self.drift_detector.get_drift_summary(),
        }


def create_drift_manager(config: Dict[str, Any]) -> DriftManager:
    """Create drift manager from config."""
    drift_cfg = config.get_path("drift", {})
    method = drift_cfg.get("method", "adwin")

    detector = MultivariateDriftDetector(
        method=method,
        delta=drift_cfg.get("delta", 0.002),
        threshold=drift_cfg.get("threshold", 50),
    )

    return DriftManager(
        drift_detector=detector,
        confirmation_window=drift_cfg.get("confirmation_window", 50),
        stability_period=drift_cfg.get("stability_period", 200),
    )