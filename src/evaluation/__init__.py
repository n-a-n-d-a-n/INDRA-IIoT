"""Evaluation module for INDRA-IIoT."""
from __future__ import annotations

from src.evaluation.metrics import (
    DetectionMetrics,
    TemporalMetrics,
    LatencyMetrics,
    EvaluationResult,
    compute_detection_metrics,
    compute_temporal_metrics,
    benchmark_latency,
    evaluate_detector,
    evaluate_ensemble,
    compare_detectors,
    save_evaluation_results,
)

__all__ = [
    "DetectionMetrics",
    "TemporalMetrics",
    "LatencyMetrics",
    "EvaluationResult",
    "compute_detection_metrics",
    "compute_temporal_metrics",
    "benchmark_latency",
    "evaluate_detector",
    "evaluate_ensemble",
    "compare_detectors",
    "save_evaluation_results",
]