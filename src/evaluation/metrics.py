"""Evaluation module for INDRA-IIoT.

Comprehensive evaluation framework for anomaly detection models,
including classification metrics, temporal metrics, and latency benchmarks.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_fscore_support,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from src.models.base import BaseAnomalyDetector
from src.ensemble.detector import EnsembleDetector, EnsembleResult


@dataclass
class DetectionMetrics:
    """Standard classification/detection metrics."""
    roc_auc: float
    pr_auc: float
    precision: float
    recall: float
    f1: float
    fpr: float
    tnr: float
    fnr: float
    tpr: float
    accuracy: float
    threshold: float
    confusion_matrix: np.ndarray


@dataclass
class TemporalMetrics:
    """Temporal/event-level detection metrics."""
    detection_delay: float  # Mean delay in samples
    detection_delay_median: float
    detection_delay_p95: float
    event_detection_rate: float  # Fraction of anomaly events detected
    event_coverage: float  # Fraction of anomalous samples covered
    false_alarm_rate: float  # False alarms per normal hour


@dataclass
class LatencyMetrics:
    """Computational performance metrics."""
    mean_latency_ms: float
    median_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    max_latency_ms: float
    throughput_samples_per_sec: float
    memory_usage_mb: Optional[float] = None
    model_size_mb: Optional[float] = None


@dataclass
class EvaluationResult:
    """Complete evaluation result for a detector."""
    detector_name: str
    detection: DetectionMetrics
    temporal: TemporalMetrics
    latency: LatencyMetrics
    scores: np.ndarray
    predictions: np.ndarray
    labels: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)


def compute_detection_metrics(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    threshold: float,
) -> DetectionMetrics:
    """Compute standard detection metrics."""
    y_pred = (y_scores > threshold).astype(int)

    # Handle edge cases
    if len(np.unique(y_true)) == 1:
        # Only one class in y_true
        roc_auc = 0.5
        pr_auc = float(y_true.mean()) if y_true.mean() > 0 else 0.0
    else:
        roc_auc = float(roc_auc_score(y_true, y_scores))
        pr_auc = float(average_precision_score(y_true, y_scores))

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0

    return DetectionMetrics(
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        fpr=float(fpr),
        tnr=float(tnr),
        fnr=float(fnr),
        tpr=float(tpr),
        accuracy=float(accuracy),
        threshold=threshold,
        confusion_matrix=np.array([[tn, fp], [fn, tp]]),
    )


def compute_temporal_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    timestamps: Optional[np.ndarray] = None,
    sampling_interval: float = 1.0,
) -> TemporalMetrics:
    """Compute temporal/event-level metrics.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        timestamps: Optional timestamps (for time-based metrics)
        sampling_interval: Seconds per sample
    """
    # Find anomaly events in ground truth
    true_events = _find_events(y_true)
    pred_events = _find_events(y_pred)

    # Detection delay: for each true event, find when it was first detected
    delays = []
    detected_events = 0
    covered_samples = 0

    for t_start, t_end in true_events:
        event_detected = False
        event_delay = None

        for p_start, p_end in pred_events:
            # Check overlap
            if p_start <= t_end and p_end >= t_start:
                event_detected = True
                # Delay = first detection - event start
                delay = max(0, p_start - t_start)
                if event_delay is None or delay < event_delay:
                    event_delay = delay
                covered_samples += max(0, min(p_end, t_end) - max(p_start, t_start) + 1)

        if event_detected:
            detected_events += 1
            if event_delay is not None:
                delays.append(event_delay * sampling_interval)

    total_anomaly_samples = y_true.sum()
    event_detection_rate = detected_events / len(true_events) if true_events else 0.0
    event_coverage = covered_samples / total_anomaly_samples if total_anomaly_samples > 0 else 0.0

    # False alarm rate: false positive events per normal hour
    normal_samples = (y_true == 0).sum()
    false_alarms = len([e for e in pred_events if not _overlaps_true(e, true_events)])
    normal_hours = normal_samples * sampling_interval / 3600
    false_alarm_rate = false_alarms / normal_hours if normal_hours > 0 else 0.0

    return TemporalMetrics(
        detection_delay=float(np.mean(delays)) if delays else 0.0,
        detection_delay_median=float(np.median(delays)) if delays else 0.0,
        detection_delay_p95=float(np.percentile(delays, 95)) if delays else 0.0,
        event_detection_rate=event_detection_rate,
        event_coverage=event_coverage,
        false_alarm_rate=false_alarm_rate,
    )


def _find_events(labels: np.ndarray) -> List[Tuple[int, int]]:
    """Find contiguous anomaly events in binary labels."""
    events = []
    in_event = False
    start = 0

    for i, label in enumerate(labels):
        if label == 1 and not in_event:
            in_event = True
            start = i
        elif label == 0 and in_event:
            in_event = False
            events.append((start, i - 1))

    if in_event:
        events.append((start, len(labels) - 1))

    return events


def _overlaps_true(event: Tuple[int, int], true_events: List[Tuple[int, int]]) -> bool:
    """Check if predicted event overlaps with any true event."""
    p_start, p_end = event
    for t_start, t_end in true_events:
        if p_start <= t_end and p_end >= t_start:
            return True
    return False


def benchmark_latency(
    detector: Union[BaseAnomalyDetector, EnsembleDetector],
    X: np.ndarray,
    n_warmup: int = 10,
    n_runs: int = 100,
    batch_size: int = 1,
) -> LatencyMetrics:
    """Benchmark inference latency."""
    # Warmup
    for _ in range(n_warmup):
        _ = detector.score_samples(X[:batch_size])

    # Timed runs
    latencies = []
    n_samples = min(len(X), n_runs * batch_size)

    for i in range(0, n_samples, batch_size):
        batch = X[i:i+batch_size]
        start = time.perf_counter()
        _ = detector.score_samples(batch)
        elapsed = (time.perf_counter() - start) * 1000  # ms
        latencies.append(elapsed / len(batch))  # Per-sample latency

    latencies = np.array(latencies)

    return LatencyMetrics(
        mean_latency_ms=float(latencies.mean()),
        median_latency_ms=float(np.median(latencies)),
        p50_latency_ms=float(np.percentile(latencies, 50)),
        p95_latency_ms=float(np.percentile(latencies, 95)),
        p99_latency_ms=float(np.percentile(latencies, 99)),
        max_latency_ms=float(latencies.max()),
        throughput_samples_per_sec=1000.0 / latencies.mean() if latencies.mean() > 0 else 0.0,
    )


def evaluate_detector(
    detector: Union[BaseAnomalyDetector, EnsembleDetector],
    X_test: np.ndarray,
    y_test: np.ndarray,
    timestamps: Optional[np.ndarray] = None,
    threshold: Optional[float] = None,
    sampling_interval: float = 1.0,
    benchmark_latency_flag: bool = True,
) -> EvaluationResult:
    """Complete evaluation of a single detector."""
    # Get scores
    if isinstance(detector, EnsembleDetector):
        result = detector.score_samples(X_test)
        scores = result.anomaly_score
        if threshold is None:
            threshold = 0.5
        predictions = detector.predict(X_test, threshold=threshold)
    else:
        scores = detector.score_samples(X_test)
        if threshold is None:
            threshold = detector._default_threshold()
        predictions = detector.predict(X_test, threshold=threshold)

    # Detection metrics
    detection = compute_detection_metrics(y_test, scores, threshold)

    # Temporal metrics
    temporal = compute_temporal_metrics(y_test, predictions, timestamps, sampling_interval)

    # Latency
    latency = None
    if benchmark_latency_flag:
        latency = benchmark_latency(detector, X_test)

    return EvaluationResult(
        detector_name=detector.name,
        detection=detection,
        temporal=temporal,
        latency=latency,
        scores=scores,
        predictions=predictions,
        labels=y_test,
        metadata={"threshold": threshold},
    )


def evaluate_ensemble(
    ensemble: EnsembleDetector,
    X_test: np.ndarray,
    y_test: np.ndarray,
    timestamps: Optional[np.ndarray] = None,
    thresholds: Optional[Dict[str, float]] = None,
    min_agreement: int = 1,
    sampling_interval: float = 1.0,
) -> EvaluationResult:
    """Evaluate ensemble with detailed per-model breakdown."""
    result = ensemble.predict_with_details(X_test, threshold=0.5, min_agreement=min_agreement)

    scores = result["anomaly_score"]
    predictions = result["predictions"]

    detection = compute_detection_metrics(y_test, scores, 0.5)
    temporal = compute_temporal_metrics(y_test, predictions, timestamps, sampling_interval)
    latency = benchmark_latency(ensemble, X_test)

    # Per-model metrics
    model_metrics = {}
    for model_name in ensemble.models:
        model_scores = result["model_scores"][model_name]
        model_preds = result["individual_predictions"][model_name]
        model_metrics[model_name] = {
            "detection": compute_detection_metrics(y_test, model_scores, ensemble.models[model_name]._default_threshold()),
            "temporal": compute_temporal_metrics(y_test, model_preds, timestamps, sampling_interval),
        }

    return EvaluationResult(
        detector_name="ensemble",
        detection=detection,
        temporal=temporal,
        latency=latency,
        scores=scores,
        predictions=predictions,
        labels=y_test,
        metadata={
            "threshold": 0.5,
            "min_agreement": min_agreement,
            "model_weights": result["weights"],
            "model_metrics": model_metrics,
        },
    )


def compare_detectors(
    detectors: Dict[str, Union[BaseAnomalyDetector, EnsembleDetector]],
    X_test: np.ndarray,
    y_test: np.ndarray,
    timestamps: Optional[np.ndarray] = None,
    sampling_interval: float = 1.0,
) -> pd.DataFrame:
    """Compare multiple detectors and return summary DataFrame."""
    rows = []

    for name, detector in detectors.items():
        if name == "ensemble" and isinstance(detector, EnsembleDetector):
            result = evaluate_ensemble(detector, X_test, y_test, timestamps, sampling_interval=sampling_interval)
        else:
            result = evaluate_detector(detector, X_test, y_test, timestamps, sampling_interval=sampling_interval)

        row = {
            "Model": name,
            "ROC-AUC": result.detection.roc_auc,
            "PR-AUC": result.detection.pr_auc,
            "Precision": result.detection.precision,
            "Recall": result.detection.recall,
            "F1": result.detection.f1,
            "FPR": result.detection.fpr,
            "Detection Delay (s)": result.temporal.detection_delay,
            "Event Detection Rate": result.temporal.event_detection_rate,
            "Event Coverage": result.temporal.event_coverage,
            "False Alarm Rate (per hr)": result.temporal.false_alarm_rate,
        }

        if result.latency:
            row.update({
                "Latency Mean (ms)": result.latency.mean_latency_ms,
                "Latency P95 (ms)": result.latency.p95_latency_ms,
                "Latency P99 (ms)": result.latency.p99_latency_ms,
                "Throughput (Hz)": result.latency.throughput_samples_per_sec,
            })

        rows.append(row)

    return pd.DataFrame(rows)


def save_evaluation_results(
    results: Dict[str, EvaluationResult],
    path: str,
) -> None:
    """Save evaluation results to JSON."""
    import json
    data = {}
    for name, result in results.items():
        data[name] = {
            "detector_name": result.detector_name,
            "detection": {
                "roc_auc": result.detection.roc_auc,
                "pr_auc": result.detection.pr_auc,
                "precision": result.detection.precision,
                "recall": result.detection.recall,
                "f1": result.detection.f1,
                "fpr": result.detection.fpr,
                "tnr": result.detection.tnr,
                "fnr": result.detection.fnr,
                "tpr": result.detection.tpr,
                "accuracy": result.detection.accuracy,
                "threshold": result.detection.threshold,
            },
            "temporal": {
                "detection_delay": result.temporal.detection_delay,
                "detection_delay_median": result.temporal.detection_delay_median,
                "detection_delay_p95": result.temporal.detection_delay_p95,
                "event_detection_rate": result.temporal.event_detection_rate,
                "event_coverage": result.temporal.event_coverage,
                "false_alarm_rate": result.temporal.false_alarm_rate,
            },
            "latency": {
                "mean_latency_ms": result.latency.mean_latency_ms if result.latency else None,
                "median_latency_ms": result.latency.median_latency_ms if result.latency else None,
                "p95_latency_ms": result.latency.p95_latency_ms if result.latency else None,
                "p99_latency_ms": result.latency.p99_latency_ms if result.latency else None,
                "throughput_samples_per_sec": result.latency.throughput_samples_per_sec if result.latency else None,
            },
            "metadata": result.metadata,
        }
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)