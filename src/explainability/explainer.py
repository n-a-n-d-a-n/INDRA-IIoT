"""Explainability module for INDRA-IIoT.

Generates human-readable explanations for detected anomalies, identifying
contributing sensors, deviation magnitudes, and temporal context.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.features.engineering import FeatureMetadata
from src.models.base import BaseAnomalyDetector


@dataclass
class SensorContribution:
    """Contribution of a single sensor to an anomaly."""
    sensor_name: str
    contribution_score: float  # 0-1, higher = more contribution
    deviation_magnitude: float  # How many std deviations from normal
    feature_type: str  # raw, roll_mean, diff1, etc.
    direction: str  # "high" or "low"
    persistence: int  # How many consecutive samples anomalous


@dataclass
class AnomalyExplanation:
    """Complete explanation for an anomaly."""
    timestamp: pd.Timestamp
    anomaly_score: float
    severity: str  # "low", "medium", "high", "critical"
    model_agreement: int  # Number of models detecting
    total_models: int
    model_votes: Dict[str, int]  # Per-model binary vote

    # Primary contributing sensor
    primary_sensor: str
    primary_deviation: float
    primary_direction: str

    # Supporting sensors
    contributing_sensors: List[SensorContribution]
    n_contributing: int

    # Temporal context
    deviation_duration: int  # Seconds/samples
    deviation_start: Optional[pd.Timestamp]

    # Correlation context
    correlated_sensors: List[str]
    operating_mode: str

    # Human-readable summary
    summary: str
    recommended_action: str

    # Raw data for debugging
    raw_scores: Dict[str, float] = field(default_factory=dict)
    per_feature_scores: Optional[Dict[str, float]] = None


class Explainer:
    """Generates explanations for anomaly detections."""

    def __init__(
        self,
        feature_metadata: FeatureMetadata,
        sensor_threshold_std: float = 2.0,
        min_contribution: float = 0.05,
        max_contributors: int = 5,
    ):
        """
        Args:
            feature_metadata: FeatureMetadata from feature engineer
            sensor_threshold_std: Minimum std deviations to consider contributing
            min_contribution: Minimum contribution score to include
            max_contributors: Max number of sensors in explanation
        """
        self.feature_metadata = feature_metadata
        self.sensor_threshold_std = sensor_threshold_std
        self.min_contribution = min_contribution
        self.max_contributors = max_contributors

        # Sensor groups for correlation context
        self.sensor_groups = self._build_sensor_groups()

    def _build_sensor_groups(self) -> Dict[str, List[str]]:
        """Build mapping of sensors to their physically related sensors."""
        groups = {}
        for sensor, features in self.feature_metadata.sensor_to_features.items():
            base = sensor.split("_")[0] if "_" in sensor else sensor
            train_id = "".join(c for c in sensor if c.isdigit())[:3]
            group_key = f"{base}_{train_id}" if train_id else base

            if group_key not in groups:
                groups[group_key] = []
            groups[group_key].append(sensor)

        return groups

    def _get_correlated_sensors(self, sensor: str) -> List[str]:
        """Get sensors in the same physical group."""
        base = sensor.split("_")[0] if "_" in sensor else sensor
        train_id = "".join(c for c in sensor if c.isdigit())[:3]
        group_key = f"{base}_{train_id}" if train_id else base
        return [s for s in self.sensor_groups.get(group_key, []) if s != sensor]

    def explain(
        self,
        timestamp: pd.Timestamp,
        anomaly_score: float,
        model_scores: Dict[str, float],
        model_predictions: Dict[str, int],
        per_feature_scores: Optional[Dict[str, float]] = None,
        recent_scores: Optional[List[float]] = None,
        operating_mode: str = "unknown",
        sensor_values: Optional[Dict[str, float]] = None,
        sensor_baselines: Optional[Dict[str, Tuple[float, float]]] = None,  # (mean, std)
    ) -> AnomalyExplanation:
        """Generate full explanation for an anomaly."""
        # Model agreement
        total_models = len(model_predictions)
        model_agreement = sum(model_predictions.values())
        model_votes = {k: v for k, v in model_predictions.items()}

        # Severity
        severity = self._score_to_severity(anomaly_score)

        # Find contributing sensors from per-feature scores
        contributions = self._compute_contributions(
            per_feature_scores, sensor_values, sensor_baselines
        )

        # Primary sensor
        if contributions:
            primary = contributions[0]
            primary_sensor = primary.sensor_name
            primary_deviation = primary.deviation_magnitude
            primary_direction = primary.direction
        else:
            primary_sensor = "unknown"
            primary_deviation = 0.0
            primary_direction = "unknown"

        # Correlated sensors
        correlated = self._get_correlated_sensors(primary_sensor)
        correlated_active = [s for s in correlated if any(c.sensor_name == s for c in contributions)]

        # Temporal context
        deviation_duration = 0
        deviation_start = None
        if recent_scores:
            for i, s in enumerate(reversed(recent_scores)):
                if s > 0.5:  # Threshold for "deviation"
                    deviation_duration += 1
                else:
                    break
            if deviation_duration > 0:
                deviation_start = timestamp - pd.Timedelta(seconds=deviation_duration)

        # Generate human-readable summary
        summary = self._generate_summary(
            anomaly_score, severity, model_agreement, total_models,
            primary_sensor, primary_deviation, primary_direction,
            correlated_active, deviation_duration, operating_mode
        )

        recommended_action = self._generate_recommendation(
            severity, primary_sensor, correlated_active, operating_mode
        )

        return AnomalyExplanation(
            timestamp=timestamp,
            anomaly_score=anomaly_score,
            severity=severity,
            model_agreement=model_agreement,
            total_models=total_models,
            model_votes=model_votes,
            primary_sensor=primary_sensor,
            primary_deviation=primary_deviation,
            primary_direction=primary_direction,
            contributing_sensors=contributions[:self.max_contributors],
            n_contributing=len(contributions),
            deviation_duration=deviation_duration,
            deviation_start=deviation_start,
            correlated_sensors=correlated_active,
            operating_mode=operating_mode,
            summary=summary,
            recommended_action=recommended_action,
            raw_scores=model_scores,
            per_feature_scores=per_feature_scores,
        )

    def _compute_contributions(
        self,
        per_feature_scores: Optional[Dict[str, float]],
        sensor_values: Optional[Dict[str, float]],
        sensor_baselines: Optional[Dict[str, Tuple[float, float]]],
    ) -> List[SensorContribution]:
        """Compute sensor contributions from per-feature anomaly scores."""
        if not per_feature_scores:
            return []

        # Aggregate per-feature scores to per-sensor
        sensor_scores: Dict[str, List[Tuple[str, float]]] = {}

        for feat_name, score in per_feature_scores.items():
            source = self.feature_metadata.get_source_sensor(feat_name)
            if source:
                # Handle multi-source features (ratios, differences)
                if "," in source:
                    sources = [s.strip() for s in source.split(",")]
                    for s in sources:
                        if s not in sensor_scores:
                            sensor_scores[s] = []
                        sensor_scores[s].append((feat_name, score))
                else:
                    if source not in sensor_scores:
                        sensor_scores[source] = []
                    sensor_scores[source].append((feat_name, score))

        contributions = []
        for sensor, feat_scores in sensor_scores.items():
            # Average score across features for this sensor
            avg_score = np.mean([s[1] for s in feat_scores])

            if avg_score < self.min_contribution:
                continue

            # Compute deviation magnitude
            deviation_magnitude = 0.0
            direction = "high"
            if sensor_baselines and sensor in sensor_baselines:
                mean, std = sensor_baselines[sensor]
                if sensor_values and sensor in sensor_values:
                    val = sensor_values[sensor]
                    deviation_magnitude = abs(val - mean) / (std + 1e-8)
                    direction = "high" if val > mean else "low"

            # Feature type of highest scoring feature
            feat_types = [self.feature_metadata.feature_provenance.get(s[0], ("", "", {}))[1] for s in feat_scores]
            primary_feat_type = max(set(feat_types), key=feat_types.count) if feat_types else "unknown"

            # Persistence (would need history - placeholder)
            persistence = 1

            contributions.append(SensorContribution(
                sensor_name=sensor,
                contribution_score=avg_score,
                deviation_magnitude=deviation_magnitude,
                feature_type=primary_feat_type,
                direction=direction,
                persistence=persistence,
            ))

        # Sort by contribution score
        contributions.sort(key=lambda c: c.contribution_score, reverse=True)
        return contributions

    def _score_to_severity(self, score: float) -> str:
        if score >= 0.9:
            return "critical"
        elif score >= 0.7:
            return "high"
        elif score >= 0.5:
            return "medium"
        else:
            return "low"

    def _generate_summary(
        self,
        anomaly_score: float,
        severity: str,
        model_agreement: int,
        total_models: int,
        primary_sensor: str,
        primary_deviation: float,
        primary_direction: str,
        correlated_sensors: List[str],
        deviation_duration: int,
        operating_mode: str,
    ) -> str:
        parts = [
            f"ANOMALY DETECTED (Severity: {severity.upper()})",
            f"Anomaly Score: {anomaly_score:.2f}",
            f"Model Agreement: {model_agreement}/{total_models}",
            "",
            f"Primary contributing sensor: {primary_sensor}",
        ]

        if primary_deviation > 0:
            parts.append(f"Deviation: {primary_direction.capitalize()} by {primary_deviation:.1f} standard deviations from learned baseline")

        if correlated_sensors:
            parts.append(f"Supporting sensors: {', '.join(correlated_sensors)}")

        if deviation_duration > 0:
            parts.append(f"Temporal evidence: Deviation persisted for {deviation_duration} seconds.")

        parts.append(f"Operating regime: {operating_mode}")

        return "\n".join(parts)

    def _generate_recommendation(
        self,
        severity: str,
        primary_sensor: str,
        correlated_sensors: List[str],
        operating_mode: str,
    ) -> str:
        if severity in ("critical", "high"):
            base = f"URGENT: Investigate {primary_sensor} immediately."
        else:
            base = f"Investigate {primary_sensor} and verify sensor/actuator state."

        if correlated_sensors:
            base += f" Check correlated sensors: {', '.join(correlated_sensors)}."

        if operating_mode in ("startup", "shutdown", "transition"):
            base += " Note: Plant is in transition mode; some deviation may be expected."

        return base

    def explain_batch(
        self,
        timestamps: List[pd.Timestamp],
        anomaly_scores: np.ndarray,
        model_scores_list: List[Dict[str, float]],
        model_predictions_list: List[Dict[str, int]],
        per_feature_scores_list: Optional[List[Dict[str, float]]] = None,
        operating_modes: Optional[List[str]] = None,
        sensor_values_list: Optional[List[Dict[str, float]]] = None,
        sensor_baselines: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> List[AnomalyExplanation]:
        """Generate explanations for a batch of anomalies."""
        explanations = []
        per_feature_scores_list = per_feature_scores_list or [None] * len(timestamps)
        operating_modes = operating_modes or ["unknown"] * len(timestamps)
        sensor_values_list = sensor_values_list or [None] * len(timestamps)

        for i, ts in enumerate(timestamps):
            exp = self.explain(
                timestamp=ts,
                anomaly_score=anomaly_scores[i],
                model_scores=model_scores_list[i],
                model_predictions=model_predictions_list[i],
                per_feature_scores=per_feature_scores_list[i],
                operating_mode=operating_modes[i],
                sensor_values=sensor_values_list[i],
                sensor_baselines=sensor_baselines,
            )
            explanations.append(exp)

        return explanations


def format_explanation(explanation: AnomalyExplanation) -> str:
    """Format explanation as human-readable text."""
    lines = [
        "=" * 60,
        "ANOMALY EXPLANATION",
        "=" * 60,
        f"Timestamp: {explanation.timestamp}",
        f"Severity: {explanation.severity.upper()}",
        f"Anomaly Score: {explanation.anomaly_score:.3f}",
        f"Model Agreement: {explanation.model_agreement}/{explanation.total_models}",
        "",
        f"Primary Sensor: {explanation.primary_sensor}",
        f"Deviation: {explanation.primary_direction.capitalize()} by {explanation.primary_deviation:.1f}σ",
        "",
        f"Contributing Sensors ({explanation.n_contributing} total):",
    ]

    for c in explanation.contributing_sensors:
        lines.append(f"  - {c.sensor_name}: contribution={c.contribution_score:.3f}, "
                     f"deviation={c.deviation_magnitude:.1f}σ ({c.direction}), type={c.feature_type}")

    if explanation.correlated_sensors:
        lines.append(f"\nCorrelated Sensors: {', '.join(explanation.correlated_sensors)}")

    if explanation.deviation_duration > 0:
        lines.append(f"Duration: {explanation.deviation_duration} seconds")

    lines.append(f"\nOperating Mode: {explanation.operating_mode}")
    lines.append("")
    lines.append("SUMMARY:")
    lines.append(explanation.summary)
    lines.append("")
    lines.append("RECOMMENDED ACTION:")
    lines.append(explanation.recommended_action)
    lines.append("=" * 60)

    return "\n".join(lines)


def explanation_to_dict(explanation: AnomalyExplanation) -> Dict[str, Any]:
    """Convert explanation to dictionary for JSON serialization."""
    return {
        "timestamp": str(explanation.timestamp),
        "anomaly_score": explanation.anomaly_score,
        "severity": explanation.severity,
        "model_agreement": explanation.model_agreement,
        "total_models": explanation.total_models,
        "model_votes": explanation.model_votes,
        "primary_sensor": explanation.primary_sensor,
        "primary_deviation": explanation.primary_deviation,
        "primary_direction": explanation.primary_direction,
        "contributing_sensors": [
            {
                "sensor": c.sensor_name,
                "contribution": c.contribution_score,
                "deviation_magnitude": c.deviation_magnitude,
                "feature_type": c.feature_type,
                "direction": c.direction,
            }
            for c in explanation.contributing_sensors
        ],
        "correlated_sensors": explanation.correlated_sensors,
        "deviation_duration": explanation.deviation_duration,
        "deviation_start": str(explanation.deviation_start) if explanation.deviation_start else None,
        "operating_mode": explanation.operating_mode,
        "summary": explanation.summary,
        "recommended_action": explanation.recommended_action,
    }