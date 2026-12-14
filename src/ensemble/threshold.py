"""Adaptive thresholding for INDRA-IIoT anomaly detection.

Implements both static and adaptive thresholds for converting continuous
anomaly scores into binary predictions. Adaptive threshold uses recent
normal score distribution to maintain consistent false positive rate.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


class ThresholdStrategy(ABC):
    """Base class for threshold strategies."""

    @abstractmethod
    def fit(self, normal_scores: np.ndarray) -> "ThresholdStrategy":
        """Calibrate threshold on known normal data."""
        pass

    @abstractmethod
    def get_threshold(self) -> float:
        """Return current threshold value."""
        pass

    @abstractmethod
    def update(self, score: float, is_normal: bool = True) -> None:
        """Update threshold with new score (for adaptive strategies)."""
        pass

    @abstractmethod
    def predict(self, scores: np.ndarray) -> np.ndarray:
        """Convert scores to binary predictions."""
        pass


@dataclass
class StaticThreshold(ThresholdStrategy):
    """Fixed percentile-based threshold."""

    percentile: float = 99.0
    threshold_: float = 0.0

    def fit(self, normal_scores: np.ndarray) -> "StaticThreshold":
        self.threshold_ = float(np.clip(np.percentile(normal_scores, self.percentile), 0.0, 1.0))
        return self

    def get_threshold(self) -> float:
        return self.threshold_

    def update(self, score: float, is_normal: bool = True) -> None:
        # Static threshold doesn't update
        pass

    def predict(self, scores: np.ndarray) -> np.ndarray:
        return (scores > self.threshold_).astype(int)


class AdaptiveThreshold(ThresholdStrategy):
    """Adaptive threshold based on rolling window of recent normal scores.

    Maintains a rolling buffer of recent scores assumed to be normal
    (not flagged as anomalies) and sets threshold at a percentile
    of this buffer. This adapts to gradual distribution shifts while
    avoiding learning anomalies as normal.
    """

    def __init__(
        self,
        percentile: float = 99.0,
        lookback_window: int = 500,
        min_history: int = 100,
        update_frequency: int = 1,
        confirmation_window: int = 50,
    ):
        """
        Args:
            percentile: Percentile of normal scores to use as threshold
            lookback_window: Maximum number of recent normal scores to keep
            min_history: Minimum scores needed before adapting
            update_frequency: Update threshold every N samples
            confirmation_window: Wait N samples after anomaly before adding to buffer
        """
        self.percentile = percentile
        self.lookback_window = lookback_window
        self.min_history = min_history
        self.update_frequency = update_frequency
        self.confirmation_window = confirmation_window

        self.normal_buffer: deque = deque(maxlen=lookback_window)
        self.threshold_: float = 0.0
        self.n_samples_seen: int = 0
        self.n_updates: int = 0
        self._anomaly_cooldown: int = 0

    def fit(self, normal_scores: np.ndarray) -> "AdaptiveThreshold":
        """Initialize buffer with known normal scores."""
        self.normal_buffer = deque(normal_scores[-self.lookback_window:], maxlen=self.lookback_window)
        self._recompute_threshold()
        self.n_samples_seen = len(normal_scores)
        return self

    def _recompute_threshold(self) -> None:
        if len(self.normal_buffer) >= self.min_history:
            vals = list(self.normal_buffer)
            p = np.percentile(vals, self.percentile)
            # Ensure threshold is reasonable
            self.threshold_ = float(np.clip(p, 0.0, 1.0))
        else:
            # Fallback to max if not enough history
            self.threshold_ = float(np.clip(max(self.normal_buffer) if self.normal_buffer else 0.5, 0.0, 1.0))

    def get_threshold(self) -> float:
        return self.threshold_

    def update(self, score: float, is_normal: bool = True) -> None:
        """Update buffer with new score if it's considered normal."""
        self.n_samples_seen += 1

        # Don't add scores during anomaly cooldown
        if self._anomaly_cooldown > 0:
            self._anomaly_cooldown -= 1
            is_normal = False

        if is_normal:
            self.normal_buffer.append(score)

            # Periodic threshold update
            if self.n_samples_seen % self.update_frequency == 0:
                self._recompute_threshold()
                self.n_updates += 1
        else:
            # Start cooldown period
            self._anomaly_cooldown = self.confirmation_window

    def predict(self, scores: np.ndarray) -> np.ndarray:
        """Vectorized prediction with adaptive threshold per sample.

        Note: This uses the current threshold for all scores. For true
        streaming behavior, use update() in a loop.
        """
        return (scores > self.threshold_).astype(int)

    def get_state(self) -> Dict[str, Any]:
        """Get current state for logging/checkpointing."""
        return {
            "threshold": self.threshold_,
            "buffer_size": len(self.normal_buffer),
            "n_samples_seen": self.n_samples_seen,
            "n_updates": self.n_updates,
            "anomaly_cooldown": self._anomaly_cooldown,
        }


class HybridThreshold(ThresholdStrategy):
    """Hybrid threshold: static initial, then adaptive after warmup."""

    def __init__(
        self,
        static_percentile: float = 99.0,
        adaptive_percentile: float = 99.0,
        lookback_window: int = 500,
        min_history: int = 100,
        warmup_samples: int = 1000,
    ):
        self.static_percentile = static_percentile
        self.adaptive = AdaptiveThreshold(
            percentile=adaptive_percentile,
            lookback_window=lookback_window,
            min_history=min_history,
        )
        self.warmup_samples = warmup_samples
        self.static_threshold_: float = 0.0
        self.n_samples_seen: int = 0
        self._use_adaptive: bool = False

    def fit(self, normal_scores: np.ndarray) -> "HybridThreshold":
        self.static_threshold_ = float(np.percentile(normal_scores, self.static_percentile))
        self.adaptive.fit(normal_scores)
        self.n_samples_seen = len(normal_scores)
        self._use_adaptive = len(normal_scores) >= self.warmup_samples
        return self

    def get_threshold(self) -> float:
        if self._use_adaptive:
            return self.adaptive.get_threshold()
        return self.static_threshold_

    def update(self, score: float, is_normal: bool = True) -> None:
        self.n_samples_seen += 1

        if not self._use_adaptive and self.n_samples_seen >= self.warmup_samples:
            self._use_adaptive = True

        if self._use_adaptive:
            self.adaptive.update(score, is_normal)
        else:
            # During warmup, don't adapt
            pass

    def predict(self, scores: np.ndarray) -> np.ndarray:
        return (scores > self.get_threshold()).astype(int)

    def get_state(self) -> Dict[str, Any]:
        return {
            "mode": "adaptive" if self._use_adaptive else "static",
            "threshold": self.get_threshold(),
            "static_threshold": self.static_threshold_,
            "adaptive_state": self.adaptive.get_state() if self._use_adaptive else None,
        }


def create_threshold_strategy(config: Dict[str, Any]) -> ThresholdStrategy:
    """Factory to create threshold strategy from config."""
    method = config.get("method", "adaptive")

    if method == "static":
        return StaticThreshold(percentile=config.get("static_percentile", 99.0))
    elif method == "adaptive":
        return AdaptiveThreshold(
            percentile=config.get("adaptive", {}).get("percentile", 99.0),
            lookback_window=config.get("adaptive", {}).get("lookback_window", 500),
            min_history=config.get("adaptive", {}).get("min_history", 100),
            update_frequency=config.get("adaptive", {}).get("update_frequency", 1),
            confirmation_window=config.get("adaptive", {}).get("confirmation_window", 50),
        )
    elif method == "hybrid":
        return HybridThreshold(
            static_percentile=config.get("static_percentile", 99.0),
            adaptive_percentile=config.get("adaptive", {}).get("percentile", 99.0),
            lookback_window=config.get("adaptive", {}).get("lookback_window", 500),
            min_history=config.get("adaptive", {}).get("min_history", 100),
            warmup_samples=config.get("warmup_samples", 1000),
        )
    else:
        raise ValueError(f"Unknown threshold method: {method}")