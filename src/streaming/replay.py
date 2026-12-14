"""Streaming replay engine for INDRA-IIoT.

Replays historical/synthetic data as if arriving in real-time, with
configurable speed, window building, and online inference integration.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.utils.config import LoadedConfig


@dataclass
class StreamingConfig:
    """Configuration for stream replay."""
    speed: float = 1.0          # 1.0 = real-time, >1 = faster, <1 = slower
    batch_size: int = 1         # Number of samples per batch
    window_size: int = 60       # Rolling window size for feature extraction
    max_latency_ms: float = 100 # Target max latency per batch


class StreamReplay:
    """Replays a DataFrame as a real-time stream."""

    def __init__(
        self,
        df: pd.DataFrame,
        config: Optional[StreamingConfig] = None,
        timestamp_col: str = "timestamp",
        feature_cols: Optional[List[str]] = None,
    ):
        """
        Args:
            df: DataFrame with timestamp column and features
            config: Streaming configuration
            timestamp_col: Name of timestamp column
            feature_cols: List of feature column names (None = all except timestamp/mode/labels)
        """
        self.df = df.copy().reset_index(drop=True)
        self.config = config or StreamingConfig()
        self.timestamp_col = timestamp_col
        self.feature_cols = feature_cols

        # Validate timestamp
        if timestamp_col not in self.df.columns:
            raise ValueError(f"Timestamp column '{timestamp_col}' not found")

        # Ensure sorted by timestamp
        self.df = self.df.sort_values(timestamp_col).reset_index(drop=True)

        # Compute time deltas
        self.df["_time_delta"] = self.df[timestamp_col].diff().dt.total_seconds().fillna(0)

    def __len__(self) -> int:
        return len(self.df)

    def __iter__(self):
        return self.stream()

    def stream(
        self,
        callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        max_batches: Optional[int] = None,
    ):
        """Generator that yields batches at configured speed.

        Args:
            callback: Optional function called with each batch
            max_batches: Maximum number of batches to yield

        Yields:
            Dict with batch data: index, timestamp, features, time_delta
        """
        batch_size = self.config.batch_size
        n_samples = len(self.df)
        n_batches = (n_samples + batch_size - 1) // batch_size

        if max_batches:
            n_batches = min(n_batches, max_batches)

        start_wall_time = time.time()
        start_data_time = self.df[self.timestamp_col].iloc[0].timestamp()

        for batch_idx in range(n_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, n_samples)
            batch_df = self.df.iloc[start_idx:end_idx]

            # Compute target wall time for this batch
            data_time = batch_df[self.timestamp_col].iloc[0].timestamp()
            target_wall_time = start_wall_time + (data_time - start_data_time) / self.config.speed

            # Sleep if we're ahead of schedule
            if self.config.speed > 0:
                elapsed = time.time() - start_wall_time
                target_elapsed = (data_time - start_data_time) / self.config.speed
                sleep_time = target_elapsed - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

            # Prepare batch data
            if self.feature_cols:
                features = batch_df[self.feature_cols].values
            else:
                exclude = {self.timestamp_col, "operating_mode", "is_anomaly", "anomaly_type", "anomaly_id", "_time_delta"}
                features = batch_df[[c for c in batch_df.columns if c not in exclude]].values

            batch_data = {
                "batch_idx": batch_idx,
                "indices": batch_df.index.values,
                "timestamps": batch_df[self.timestamp_col].values,
                "features": features,
                "time_deltas": batch_df["_time_delta"].values,
                "operating_mode": batch_df["operating_mode"].values if "operating_mode" in batch_df.columns else None,
                "is_anomaly": batch_df["is_anomaly"].values if "is_anomaly" in batch_df.columns else None,
                "anomaly_type": batch_df["anomaly_type"].values if "anomaly_type" in batch_df.columns else None,
            }

            if callback:
                callback(batch_data)

            yield batch_data


class WindowBuilder:
    """Builds rolling windows from streaming data for feature extraction."""

    def __init__(self, window_size: int, feature_dim: int):
        self.window_size = window_size
        self.feature_dim = feature_dim
        self.buffer: List[np.ndarray] = []
        self.timestamps: List[pd.Timestamp] = []

    def add(self, features: np.ndarray, timestamp: pd.Timestamp) -> Optional[np.ndarray]:
        """Add a sample and return window if ready."""
        self.buffer.append(features)
        self.timestamps.append(timestamp)

        if len(self.buffer) > self.window_size:
            self.buffer.pop(0)
            self.timestamps.pop(0)

        if len(self.buffer) == self.window_size:
            return np.array(self.buffer)  # Shape: (window_size, feature_dim)
        return None

    def get_current_window(self) -> Optional[np.ndarray]:
        """Get current window without adding."""
        if len(self.buffer) == self.window_size:
            return np.array(self.buffer)
        return None

    def reset(self) -> None:
        self.buffer.clear()
        self.timestamps.clear()


class StreamingInference:
    """End-to-end streaming inference pipeline."""

    def __init__(
        self,
        feature_engineer,
        ensemble_detector,
        threshold_strategy,
        window_size: int = 60,
    ):
        """
        Args:
            feature_engineer: Fitted TemporalFeatureEngineer
            ensemble_detector: Fitted EnsembleDetector
            threshold_strategy: Fitted ThresholdStrategy
            window_size: Rolling window size
        """
        self.feature_engineer = feature_engineer
        self.ensemble_detector = ensemble_detector
        self.threshold_strategy = threshold_strategy
        self.window_size = window_size

        self.window_builder = WindowBuilder(window_size, feature_dim=0)  # Will be set on first call
        self.latencies: List[float] = []
        self.predictions: List[Dict[str, Any]] = []

    def process_batch(self, batch_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Process a batch from StreamReplay.

        Returns list of prediction results, one per sample in batch.
        """
        results = []
        features = batch_data["features"]  # Shape: (batch_size, n_features)
        timestamps = batch_data["timestamps"]
        batch_size = len(features)

        for i in range(batch_size):
            sample_start = time.time()

            sample_features = features[i:i+1]  # Keep 2D
            timestamp = timestamps[i]

            # Build window
            if self.window_builder.feature_dim == 0:
                self.window_builder.feature_dim = sample_features.shape[1]

            window = self.window_builder.add(sample_features[0], timestamp)

            if window is not None:
                # Extract temporal features from window
                # Note: In production, this would use the fitted feature engineer
                # For now, we use the last row's features as a simplified approach
                window_df = pd.DataFrame(window, columns=self.feature_engineer.get_feature_names())
                temporal_features = self.feature_engineer.transform(window_df)
                current_features = temporal_features.iloc[[-1]].values
            else:
                # Not enough history yet - use raw features
                current_features = sample_features

            # Ensemble inference
            result = self.ensemble_detector.predict_with_details(current_features)

            # Threshold update (adaptive)
            is_normal = not result["predictions"][0]
            self.threshold_strategy.update(result["anomaly_score"][0], is_normal=is_normal)

            # Final prediction with updated threshold
            final_pred = self.threshold_strategy.predict(np.array([result["anomaly_score"][0]]))[0]

            latency_ms = (time.time() - sample_start) * 1000
            self.latencies.append(latency_ms)

            pred_result = {
                "timestamp": timestamp,
                "anomaly_score": float(result["anomaly_score"][0]),
                "model_scores": {k: float(v[0]) for k, v in result["model_scores"].items()},
                "model_agreement": int(result["model_agreement"][0]),
                "individual_predictions": {k: int(v[0]) for k, v in result["individual_predictions"].items()},
                "threshold": float(self.threshold_strategy.get_threshold()),
                "prediction": int(final_pred),
                "latency_ms": latency_ms,
            }
            results.append(pred_result)
            self.predictions.append(pred_result)

        return results

    def get_latency_stats(self) -> Dict[str, float]:
        if not self.latencies:
            return {}
        return {
            "mean_ms": float(np.mean(self.latencies)),
            "median_ms": float(np.median(self.latencies)),
            "p95_ms": float(np.percentile(self.latencies, 95)),
            "p99_ms": float(np.percentile(self.latencies, 99)),
            "max_ms": float(np.max(self.latencies)),
            "throughput_hz": 1000.0 / np.mean(self.latencies) if np.mean(self.latencies) > 0 else 0,
        }


def run_streaming_inference(
    df: pd.DataFrame,
    feature_engineer,
    ensemble_detector,
    threshold_strategy,
    config: Optional[StreamingConfig] = None,
    feature_cols: Optional[List[str]] = None,
    max_samples: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Convenience function to run full streaming inference on a DataFrame."""
    stream = StreamReplay(df, config, feature_cols=feature_cols)
    inference = StreamingInference(feature_engineer, ensemble_detector, threshold_strategy)

    all_results = []
    for batch in stream.stream(max_batches=max_samples):
        results = inference.process_batch(batch)
        all_results.extend(results)

    return all_results