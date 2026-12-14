"""SWaT Explainability Engine for INDRA-IIoT.

Provides evidence-based anomaly explanations for the SWaT industrial testbed.
Strict Discipline:
- Reference baselines are derived EXCLUSIVELY from SWaT Train Normal (first 70% of normal operation).
- Uses non-causal evidence wording: "Sensor deviation associated with this anomaly" rather than causal claims.
- Compares real-time sensor telemetry against learned normal baselines (mean, std, median, IQR).
- Calculates model consensus across all 4 detectors (IF, DBSCAN, Autoencoder, GMM) + Equal Ensemble.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd


@dataclass
class SWaTSensorDeviation:
    """Deviation of an individual SWaT sensor channel relative to normal baseline."""
    sensor: str
    current_value: float
    normal_mean: float
    normal_std: float
    normal_median: float
    abs_deviation: float
    rel_deviation: float  # Z-score magnitude: |x - mean| / std
    direction: str       # "Elevated (+)" or "Depressed (-)"
    is_extreme: bool     # True if rel_deviation >= 2.0 std deviations

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SWaTAnomalyExplanation:
    """Comprehensive, evidence-based anomaly explanation for SWaT events."""
    timestamp: str
    ensemble_score: float
    threshold: float
    is_alert: bool
    severity: str
    model_scores: Dict[str, float]
    model_votes: Dict[str, int]
    model_agreement_count: int
    model_agreement_total: int
    model_agreement_str: str
    top_contributing_sensors: List[SWaTSensorDeviation]
    scenario_info: Optional[Dict[str, Any]] = None
    summary_text: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["top_contributing_sensors"] = [s.to_dict() for s in self.top_contributing_sensors]
        return d


class SWaTExplainer:
    """Generates evidence-based explanations for SWaT telemetry and anomaly scores."""

    DEFAULT_THRESHOLDS = {
        "if": 1.0,
        "dbscan": 0.01,
        "ae": 1.0,
        "gmm": 0.0,
        "ensemble": 0.4533,
    }

    def __init__(
        self,
        baselines_path: str = "results/swat/sensor_baselines.json",
        training_config_path: str = "results/swat/training_config.json",
        scenario_metadata_path: str = "data/processed/swat/attack_metadata.json",
    ):
        self.baselines_path = baselines_path
        self.baselines: Dict[str, Dict[str, float]] = {}
        self.active_features: List[str] = []
        self.thresholds: Dict[str, float] = dict(self.DEFAULT_THRESHOLDS)
        self.scenarios: List[Dict[str, Any]] = []

        self._load_baselines()
        self._load_config(training_config_path)
        self._load_scenarios(scenario_metadata_path)

    def _load_baselines(self):
        """Load precomputed Train Normal baselines if available."""
        if os.path.exists(self.baselines_path):
            with open(self.baselines_path, "r") as f:
                self.baselines = json.load(f)
        else:
            self.baselines = {}

    def _load_config(self, config_path: str):
        """Load active features and thresholds from training config."""
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                cfg = json.load(f)
            self.active_features = cfg.get("active_features", list(self.baselines.keys()))
            if "thresholds" in cfg:
                for k, v in cfg["thresholds"].items():
                    self.thresholds[k] = float(v)

    def _load_scenarios(self, metadata_path: str):
        """Load attack scenario catalog from attack_metadata.json."""
        if os.path.exists(metadata_path):
            try:
                with open(metadata_path, "r") as f:
                    meta = json.load(f)
                self.scenarios = meta.get("attacks", [])
            except Exception:
                self.scenarios = []

    def find_scenario_for_timestamp(self, ts: Union[str, pd.Timestamp]) -> Optional[Dict[str, Any]]:
        """Find matching ground truth attack scenario for a timestamp if one exists."""
        if not self.scenarios:
            return None

        t = pd.to_datetime(ts)
        for atk in self.scenarios:
            try:
                t_start = pd.to_datetime(atk.get("start_time"))
                end_str = str(atk.get("end_time", "")).strip()
                if len(end_str) == 8:
                    t_end = pd.to_datetime(f"{t_start.strftime('%Y-%m-%d')} {end_str}")
                else:
                    t_end = pd.to_datetime(end_str)

                if t_start <= t <= t_end:
                    return {
                        "attack_id": atk.get("attack_id"),
                        "start_time": str(t_start),
                        "end_time": str(t_end),
                        "attack_point": atk.get("attack_point"),
                        "attack_type": atk.get("attack_type"),
                        "expected_impact": atk.get("expected_impact"),
                        "actual_change": atk.get("actual_change"),
                    }
            except Exception:
                continue
        return None

    def explain(
        self,
        timestamp: Union[str, pd.Timestamp],
        sensor_values: Dict[str, float],
        model_scores: Dict[str, float],
        top_k: int = 5,
    ) -> SWaTAnomalyExplanation:
        """Generate a complete evidence-based anomaly explanation.

        Args:
            timestamp: Event timestamp.
            sensor_values: Dictionary mapping sensor channel name to observed reading.
            model_scores: Dictionary of model scores (score_if, score_dbscan, score_ae, score_gmm, score_ensemble).
            top_k: Number of highest-deviation sensors to highlight.

        Returns:
            SWaTAnomalyExplanation object.
        """
        ts_str = str(timestamp)
        ens_score = float(model_scores.get("score_ensemble", model_scores.get("ensemble", 0.0)))
        threshold = float(self.thresholds.get("ensemble", 0.4533))
        is_alert = bool(ens_score >= threshold)

        # Severity classification
        if ens_score >= 0.80:
            severity = "CRITICAL"
        elif ens_score >= 0.60:
            severity = "HIGH"
        elif ens_score >= threshold:
            severity = "MEDIUM"
        else:
            severity = "NORMAL"

        # Model votes
        scores_clean = {
            "if": float(model_scores.get("score_if", model_scores.get("if", 0.0))),
            "dbscan": float(model_scores.get("score_dbscan", model_scores.get("dbscan", 0.0))),
            "ae": float(model_scores.get("score_ae", model_scores.get("ae", 0.0))),
            "gmm": float(model_scores.get("score_gmm", model_scores.get("gmm", 0.0))),
            "ensemble": ens_score,
        }

        model_votes = {
            "if": int(scores_clean["if"] >= self.thresholds.get("if", 1.0)),
            "dbscan": int(scores_clean["dbscan"] >= self.thresholds.get("dbscan", 0.01)),
            "ae": int(scores_clean["ae"] >= self.thresholds.get("ae", 1.0)),
            "gmm": int(scores_clean["gmm"] > self.thresholds.get("gmm", 0.0)),
        }
        agreement_count = sum(model_votes.values())
        agreement_total = len(model_votes)
        agreement_str = f"{agreement_count}/{agreement_total} models ({', '.join([k.upper() for k, v in model_votes.items() if v]) or 'None'})"

        # Compute sensor deviations against Train Normal baseline
        deviations: List[SWaTSensorDeviation] = []
        for sensor, val in sensor_values.items():
            if sensor in self.baselines:
                b = self.baselines[sensor]
                mu = b["mean"]
                sigma = b["std"] if b["std"] > 1e-8 else 1.0
                med = b["median"]
            else:
                mu = float(val)
                sigma = 1.0
                med = float(val)

            abs_dev = abs(val - mu)
            rel_dev = abs_dev / sigma
            direction = "Elevated (+)" if val >= mu else "Depressed (-)"
            is_extreme = bool(rel_dev >= 2.0)

            deviations.append(
                SWaTSensorDeviation(
                    sensor=sensor,
                    current_value=round(float(val), 4),
                    normal_mean=round(mu, 4),
                    normal_std=round(sigma, 4),
                    normal_median=round(med, 4),
                    abs_deviation=round(abs_dev, 4),
                    rel_deviation=round(rel_dev, 2),
                    direction=direction,
                    is_extreme=is_extreme,
                )
            )

        # Sort descending by relative Z-score deviation
        deviations.sort(key=lambda d: d.rel_deviation, reverse=True)
        top_deviations = deviations[:top_k]

        # Check for scenario alignment
        scenario_match = self.find_scenario_for_timestamp(timestamp)

        # Build evidence-based non-causal summary
        summary_lines = []
        if is_alert:
            summary_lines.append(f"ANOMALY ALERT: Equal Ensemble score {ens_score:.4f} exceeds threshold {threshold:.4f} (Severity: {severity}).")
        else:
            summary_lines.append(f"NORMAL STATUS: Equal Ensemble score {ens_score:.4f} is within threshold {threshold:.4f}.")

        summary_lines.append(f"Model Consensus: {agreement_count} of {agreement_total} detectors vote anomaly.")

        if top_deviations:
            primary = top_deviations[0]
            summary_lines.append(
                f"Primary telemetry observation: Sensor deviation associated with this anomaly observed on {primary.sensor} "
                f"({primary.direction}, {primary.rel_deviation:.1f}σ from learned normal reference: observed {primary.current_value}, normal {primary.normal_mean})."
            )
            if len(top_deviations) > 1:
                secondary_names = [f"{d.sensor} ({d.rel_deviation:.1f}σ)" for d in top_deviations[1:4]]
                summary_lines.append(f"Secondary associated sensor deviations: {', '.join(secondary_names)}.")

        if scenario_match:
            summary_lines.append(
                f"Catalog Context: Timestamp aligns with documented Attack Scenario #{scenario_match['attack_id']} "
                f"(Target: {scenario_match['attack_point']}, Action: {scenario_match['attack_type']})."
            )

        summary_text = "\n".join(summary_lines)

        return SWaTAnomalyExplanation(
            timestamp=ts_str,
            ensemble_score=round(ens_score, 4),
            threshold=round(threshold, 4),
            is_alert=is_alert,
            severity=severity,
            model_scores={k: round(v, 4) for k, v in scores_clean.items()},
            model_votes=model_votes,
            model_agreement_count=agreement_count,
            model_agreement_total=agreement_total,
            model_agreement_str=agreement_str,
            top_contributing_sensors=top_deviations,
            scenario_info=scenario_match,
            summary_text=summary_text,
        )
