"""Ensemble module for INDRA-IIoT."""
from __future__ import annotations

from src.ensemble.detector import EnsembleDetector, EnsembleResult, create_ensemble_from_config
from src.ensemble.normalization import (
    ScoreNormalizer,
    PercentileNormalizer,
    RobustScaleNormalizer,
    ValidationCalibrationNormalizer,
    MinMaxNormalizer,
    MultiModelNormalizer,
    get_normalizer,
)
from src.ensemble.threshold import (
    ThresholdStrategy,
    StaticThreshold,
    AdaptiveThreshold,
    HybridThreshold,
    create_threshold_strategy,
)

__all__ = [
    "EnsembleDetector",
    "EnsembleResult",
    "create_ensemble_from_config",
    "ScoreNormalizer",
    "PercentileNormalizer",
    "RobustScaleNormalizer",
    "ValidationCalibrationNormalizer",
    "MinMaxNormalizer",
    "MultiModelNormalizer",
    "get_normalizer",
    "ThresholdStrategy",
    "StaticThreshold",
    "AdaptiveThreshold",
    "HybridThreshold",
    "create_threshold_strategy",
]