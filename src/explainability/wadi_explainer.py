"""WaDi Explainability Engine for INDRA-IIoT.

Provides evidence-based anomaly explanations for the WaDi (Water Distribution) industrial testbed.
Strict Discipline:
- Reference baselines are derived EXCLUSIVELY from WaDi Train Normal (first 70% of normal operation).
- Uses non-causal evidence wording: "Sensor deviation associated with this anomaly" rather than causal claims.
- Compares real-time sensor telemetry against learned normal baselines (mean, std, median, IQR).
- Calculates model consensus across all 4 detectors (IF, DBSCAN, Autoencoder, GMM) + Equal Ensemble.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd


@dataclass
class WADISensorDeviation:
    """Deviation of an individual WaDi sensor channel relative to normal baseline."""
    sensor: str
    current_value: float
    normal_mean: float
    normal_std: float
    normal_median: float
    abs_deviation: float
    rel_deviation: float  # Z-score magnitude: |x - mean| / std
    direction: str       # "Elevated (+)" or "Depressed (-)"
    is_extreme: bool     # True if rel_deviation >= 2.0 std deviations
    description: str = "" # Human-readable sensor name / stage

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class WADIAnomalyExplanation:
    """Comprehensive, evidence-based anomaly explanation for WaDi events."""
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
    top_contributing_sensors: List[WADISensorDeviation]
    scenario_info: Optional[Dict[str, Any]] = None
    summary_text: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["top_contributing_sensors"] = [s.to_dict() for s in self.top_contributing_sensors]
        return d


class WADIExplainer:
    """Generates evidence-based explanations for WaDi telemetry and anomaly scores."""

    DEFAULT_THRESHOLDS = {
        "if": 0.999996,
        "dbscan": 1.0,
        "ae": 1.0,
        "gmm": 1.0,
        "ensemble": 0.942921,
    }

    # High-level physical subsystem mapping for WaDi sensors
    SUBSYSTEM_MAP = {
        "1_": "Stage 1: Raw Water Intake & Primary Supply",
        "2_": "Stage 2: Elevated Reservoir & Chemical Dosing",
        "2A_": "Stage 2A: Water Quality Monitoring Loop A",
        "2B_": "Stage 2B: Water Quality Monitoring Loop B",
        "3_": "Stage 3: Consumer Distribution Network & Return",
        "LEAK": "Distribution Leakage Detection System",
        "TOTAL": "Total System Consumer Demand",
    }

    def __init__(
        self,
        baselines_path: str = "results/wadi/sensor_baselines.json",
        training_config_path: str = "results/wadi/training_config.json",
        scenario_metadata_path: str = "data/processed/wadi/attack_metadata.json",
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
            loaded_thresh = cfg.get("thresholds", {})
            for k in self.thresholds:
                if k in loaded_thresh:
                    self.thresholds[k] = float(loaded_thresh[k])

    def _load_scenarios(self, scenario_path: str):
        """Load attack scenario definitions for context injection."""
        if os.path.exists(scenario_path):
            try:
                with open(scenario_path, "r") as f:
                    meta = json.load(f)
                self.scenarios = meta.get("attacks", [])
            except Exception:
                self.scenarios = []

    def get_sensor_stage(self, sensor: str) -> str:
        """Return the physical plant stage for a sensor tag."""
        sensor_upper = sensor.upper()
        for prefix, desc in self.SUBSYSTEM_MAP.items():
            if sensor_upper.startswith(prefix):
                return desc
        return "WaDi Physical Process Channel"

    def get_top_deviations(
        self,
        sensor_readings: Dict[str, float],
        top_k: int = 5,
    ) -> List[WADISensorDeviation]:
        """Compute statistical deviation relative to Train Normal baseline."""
        deviations = []

        for sensor, current_val in sensor_readings.items():
            if sensor not in self.baselines:
                continue

            base = self.baselines[sensor]
            mean = base.get("mean", 0.0)
            std = base.get("std", 1.0)
            median = base.get("median", mean)

            # Avoid divide-by-zero
            std_safe = std if std > 1e-6 else 1.0

            abs_dev = abs(current_val - mean)
            rel_dev = abs_dev / std_safe
            direction = "Elevated (+)" if current_val >= mean else "Depressed (-)"
            is_extreme = rel_dev >= 2.0

            dev_obj = WADISensorDeviation(
                sensor=sensor,
                current_value=float(current_val),
                normal_mean=float(mean),
                normal_std=float(std),
                normal_median=float(median),
                abs_deviation=float(abs_dev),
                rel_deviation=float(rel_dev),
                direction=direction,
                is_extreme=is_extreme,
                description=self.get_sensor_stage(sensor),
            )
            deviations.append(dev_obj)

        # Sort by relative deviation (z-score magnitude) descending
        deviations.sort(key=lambda x: x.rel_deviation, reverse=True)
        return deviations[:top_k]

    def _match_scenario(self, timestamp: str) -> Optional[Dict[str, Any]]:
        """Find if a timestamp overlaps with a cataloged attack scenario."""
        try:
            ts = pd.to_datetime(timestamp)
        except Exception:
            return None

        for sc in self.scenarios:
            try:
                t_start = pd.to_datetime(sc.get("start_time") or sc.get("start"))
                t_end = pd.to_datetime(sc.get("end_time") or sc.get("end"))
                if t_start <= ts <= t_end:
                    return sc
            except Exception:
                continue
        return None

    def explain_sample(
        self,
        timestamp: str,
        ensemble_score: float,
        model_scores: Dict[str, float],
        sensor_readings: Dict[str, float],
        top_k: int = 5,
    ) -> WADIAnomalyExplanation:
        """Generate a complete evidence-based anomaly explanation for a single telemetry tick."""
        ens_thresh = self.thresholds.get("ensemble", 0.942921)
        is_alert = bool(ensemble_score >= ens_thresh)

        # Multi-model votes
        model_votes = {}
        for m_key in ["if", "dbscan", "ae", "gmm"]:
            m_score = model_scores.get(m_key, 0.0)
            m_thresh = self.thresholds.get(m_key, 1.0)
            model_votes[m_key] = 1 if m_score >= m_thresh else 0

        agree_count = sum(model_votes.values())
        agree_total = len(model_votes)
        active_voters = [k.upper() for k, v in model_votes.items() if v == 1]
        voters_str = f"({', '.join(active_voters)})" if active_voters else "(None)"
        agreement_str = f"{agree_count}/{agree_total} models {voters_str}"

        # Severity
        if ensemble_score >= 0.98 or agree_count >= 3:
            severity = "CRITICAL"
        elif ensemble_score >= ens_thresh or agree_count >= 2:
            severity = "HIGH"
        elif ensemble_score >= ens_thresh * 0.8:
            severity = "MEDIUM"
        else:
            severity = "LOW"

        # Top sensor deviations
        top_sensors = self.get_top_deviations(sensor_readings, top_k=top_k)

        # Scenario matching
        scenario_info = self._match_scenario(timestamp)

        # Summary text
        summary = self._build_summary(
            is_alert=is_alert,
            severity=severity,
            ensemble_score=ensemble_score,
            threshold=ens_thresh,
            agreement_str=agreement_str,
            top_sensors=top_sensors,
            scenario_info=scenario_info,
        )

        return WADIAnomalyExplanation(
            timestamp=str(timestamp),
            ensemble_score=float(ensemble_score),
            threshold=float(ens_thresh),
            is_alert=is_alert,
            severity=severity,
            model_scores={k: float(v) for k, v in model_scores.items()},
            model_votes=model_votes,
            model_agreement_count=agree_count,
            model_agreement_total=agree_total,
            model_agreement_str=agreement_str,
            top_contributing_sensors=top_sensors,
            scenario_info=scenario_info,
            summary_text=summary,
        )

    def _build_summary(
        self,
        is_alert: bool,
        severity: str,
        ensemble_score: float,
        threshold: float,
        agreement_str: str,
        top_sensors: List[WADISensorDeviation],
        scenario_info: Optional[Dict[str, Any]],
    ) -> str:
        """Construct non-causal evidence text for dashboard display."""
        if not is_alert:
            return f"Process telemetry within normal operating envelope. Ensemble anomaly score is {ensemble_score:.4f} (threshold: {threshold:.4f})."

        lines = [
            f"**{severity} ANOMALY FLAGGED:** Consensus agreement across {agreement_str}.",
            f"Ensemble score of **{ensemble_score:.4f}** exceeds the zero-leakage calibrated threshold (**{threshold:.4f}**).",
        ]

        if scenario_info:
            atk_id = scenario_info.get("attack_id", "N/A")
            target = scenario_info.get("target", "Process Equipment")
            desc = scenario_info.get("description", "")
            lines.append(f"**Cataloged Attack Scenario #{atk_id}:** Target: `{target}`. {desc}")

        if top_sensors:
            lines.append("\n**Primary Statistical Discrepancies (vs. Train Normal Baseline):**")
            for idx, s in enumerate(top_sensors[:3], start=1):
                lines.append(
                    f"{idx}. `{s.sensor}` ({s.description}): {s.current_value:.2f} "
                    f"({s.rel_deviation:.1f}σ {s.direction.lower()} baseline μ={s.normal_mean:.2f} ± {s.normal_std:.2f})"
                )

        lines.append("\n*Note: Sensor attributions denote statistical associations relative to Train Normal baseline and do not constitute physical causal claims.*")
        return "\n".join(lines)
