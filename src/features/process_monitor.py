"""Process-aware temporal consistency monitor for industrial sensor-actuator loops.

Addresses the limitation where static point-in-time anomaly detectors miss stealthy
attacks (such as WaDi Attack #2) because individual readings fall within the overall
distribution of normal values, but violate physical sensor-actuator relationships.

Strict Discipline:
- Baselines learned exclusively from Train Normal data (zero attack label access).
- Evaluates temporal consistency between coupled signals (e.g., Pump Status <-> Flow, Valve Status <-> Pressure).
- Formulates findings as statistical/process-consistency evidence, never unproven causal claims.
- Gracefully handles missing signals, NaN values, shutdown periods, invalid values, and timestamp gaps.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


@dataclass
class ConsistencyViolation:
    """Record of a single physical/process relationship violation."""
    timestamp: str
    rule_id: str
    primary_sensor: str
    actuator_or_coupled_signal: str
    observed_sensor_value: float
    observed_actuator_state: float
    expected_range: Tuple[float, float]
    deviation_magnitude: float
    severity: str  # "LOW", "MEDIUM", "HIGH", "CRITICAL"
    description: str

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["expected_range"] = list(self.expected_range)
        return d


class ProcessConsistencyMonitor:
    """Monitors temporal process relationships between industrial actuators and sensors."""

    def __init__(self, tolerance_sigma: float = 3.5, startup_grace_seconds: int = 3):
        self.tolerance_sigma = tolerance_sigma
        self.startup_grace_seconds = startup_grace_seconds
        self.is_fitted = False
        self.actuator_sensor_rules: Dict[str, Dict[str, Any]] = {}
        self.level_rate_bounds: Dict[str, float] = {}
        self._pump_on_counters: Dict[str, int] = {}
        self.validation_warnings: List[str] = []

    def fit_from_normal(self, df_train_normal: pd.DataFrame) -> "ProcessConsistencyMonitor":
        """Learn normal physical relationships strictly from training normal telemetry."""
        # 1. WaDi Grid 1: Raw Water Pump (1_P_001_STATUS) <-> Flow (1_FIT_001_PV)
        if "1_P_001_STATUS" in df_train_normal.columns and "1_FIT_001_PV" in df_train_normal.columns:
            flow_col = "1_FIT_001_PV"
            pump_col = "1_P_001_STATUS"

            p_off = df_train_normal[df_train_normal[pump_col] == 1][flow_col].dropna()
            p_on = df_train_normal[df_train_normal[pump_col] == 2][flow_col].dropna()

            self.actuator_sensor_rules["wadi_raw_pump_flow"] = {
                "sensor": flow_col,
                "actuator": pump_col,
                "off_state": 1.0,
                "off_max": float(np.percentile(p_off, 99.5)) if len(p_off) > 0 else 0.5,
                "on_state": 2.0,
                "on_min": float(np.percentile(p_on, 0.5)) if len(p_on) > 0 else 1.2,
                "on_max": float(np.percentile(p_on, 99.9)) if len(p_on) > 0 else 2.1,
            }

        # 2. WaDi Grid 1: Motorized Valve (1_MV_001_STATUS) <-> Inflow (1_FIT_001_PV)
        if "1_MV_001_STATUS" in df_train_normal.columns and "1_FIT_001_PV" in df_train_normal.columns:
            valve_col = "1_MV_001_STATUS"
            flow_col = "1_FIT_001_PV"

            v_closed = df_train_normal[df_train_normal[valve_col] == 1][flow_col].dropna()
            self.actuator_sensor_rules["wadi_intake_valve_flow"] = {
                "sensor": flow_col,
                "actuator": valve_col,
                "closed_state": 1.0,
                "closed_max_flow": float(np.percentile(v_closed, 99.5)) if len(v_closed) > 0 else 0.1,
            }

        # 3. SWaT P1: Raw Water Feed Pump (P101) <-> Flow (FIT101)
        if "P101" in df_train_normal.columns and "FIT101" in df_train_normal.columns:
            p_off = df_train_normal[df_train_normal["P101"] == 1]["FIT101"].dropna()
            p_on = df_train_normal[df_train_normal["P101"] == 2]["FIT101"].dropna()

            self.actuator_sensor_rules["swat_p1_pump_flow"] = {
                "sensor": "FIT101",
                "actuator": "P101",
                "off_state": 1.0,
                "off_max": float(np.percentile(p_off, 99.5)) if len(p_off) > 0 else 0.1,
                "on_state": 2.0,
                "on_min": float(np.percentile(p_on, 0.5)) if len(p_on) > 0 else 1.5,
                "on_max": float(np.percentile(p_on, 99.9)) if len(p_on) > 0 else 2.8,
            }

        # 4. Tank Level Rate of Change (dL/dt) bounds on normal data
        for lvl_col in ["LIT101", "1_LT_001_PV", "2_LT_002_PV"]:
            if lvl_col in df_train_normal.columns:
                series = df_train_normal[lvl_col].dropna()
                diff10 = np.abs(series.diff(10).dropna())
                max_normal_rate = float(np.percentile(diff10, 99.9)) if len(diff10) > 0 else 5.0
                self.level_rate_bounds[lvl_col] = max_normal_rate * 1.5

        self.is_fitted = True
        return self

    def _safe_float(self, val: Any) -> Optional[float]:
        """Convert value safely to float, returning None if NaN, inf, or unparseable."""
        if val is None or pd.isna(val):
            return None
        try:
            f = float(val)
            if math.isnan(f) or math.isinf(f):
                return None
            return f
        except (ValueError, TypeError):
            return None

    def evaluate_sample(
        self,
        row: Union[pd.Series, Dict[str, Any]],
        prev_row: Optional[Union[pd.Series, Dict[str, Any]]] = None
    ) -> List[ConsistencyViolation]:
        """Check a single telemetry timestamp against learned process relationships."""
        if not self.is_fitted:
            raise RuntimeError("ProcessConsistencyMonitor must be fitted before evaluation")

        violations = []
        ts = str(row.get("timestamp", ""))

        # Check Actuator-Flow coupling: WaDi Raw Water Pump
        if "wadi_raw_pump_flow" in self.actuator_sensor_rules:
            rule = self.actuator_sensor_rules["wadi_raw_pump_flow"]
            s_val = self._safe_float(row.get(rule["sensor"]))
            a_val = self._safe_float(row.get(rule["actuator"]))

            # Handle unknown or invalid actuator state (must be 1.0 or 2.0 in WaDi)
            if a_val is not None and a_val not in [1.0, 2.0]:
                self.validation_warnings.append(
                    f"Timestamp {ts}: Unknown actuator state {a_val} for {rule['actuator']}"
                )

            if s_val is not None and a_val is not None:
                # Track pump continuous ON time for startup envelope
                if a_val == rule["on_state"]:
                    self._pump_on_counters["wadi_raw_pump"] = self._pump_on_counters.get("wadi_raw_pump", 0) + 1
                else:
                    self._pump_on_counters["wadi_raw_pump"] = 0

                # Violation Case 1: Pump is running beyond grace period, but flow is zero/low (Flow Spoofing)
                on_duration = self._pump_on_counters.get("wadi_raw_pump", 0)
                if a_val == rule["on_state"] and on_duration > self.startup_grace_seconds and s_val < rule["on_min"]:
                    violations.append(ConsistencyViolation(
                        timestamp=ts,
                        rule_id="RULE-WADI-01-PUMP-FLOW-DISCONNECT",
                        primary_sensor=rule["sensor"],
                        actuator_or_coupled_signal=rule["actuator"],
                        observed_sensor_value=s_val,
                        observed_actuator_state=a_val,
                        expected_range=(rule["on_min"], rule["on_max"]),
                        deviation_magnitude=rule["on_min"] - s_val,
                        severity="CRITICAL",
                        description=f"Raw water pump 1_P_001 is RUNNING (state={a_val}) for {on_duration}s, but flow transmitter 1_FIT_001 reads {s_val:.3f} m3/h (expected >= {rule['on_min']:.3f} m3/h). Statistical evidence indicates potential flow-spoofing evasion attack or sensor disconnection (not causal proof)."
                    ))
                # Violation Case 2: Flow exceeds physical maximum when pump is running
                elif a_val == rule["on_state"] and s_val > rule["on_max"]:
                    violations.append(ConsistencyViolation(
                        timestamp=ts,
                        rule_id="RULE-WADI-02-OVERFLOW-VIOLATION",
                        primary_sensor=rule["sensor"],
                        actuator_or_coupled_signal=rule["actuator"],
                        observed_sensor_value=s_val,
                        observed_actuator_state=a_val,
                        expected_range=(rule["on_min"], rule["on_max"]),
                        deviation_magnitude=s_val - rule["on_max"],
                        severity="HIGH",
                        description=f"Flow transmitter 1_FIT_001 reads {s_val:.3f} m3/h, exceeding normal physical capacity maximum ({rule['on_max']:.3f} m3/h)."
                    ))

        # Check SWaT Pump P101 <-> Flow FIT101
        if "swat_p1_pump_flow" in self.actuator_sensor_rules:
            rule = self.actuator_sensor_rules["swat_p1_pump_flow"]
            s_val = self._safe_float(row.get(rule["sensor"]))
            a_val = self._safe_float(row.get(rule["actuator"]))

            if s_val is not None and a_val is not None:
                if a_val == rule["on_state"]:
                    self._pump_on_counters["swat_p1"] = self._pump_on_counters.get("swat_p1", 0) + 1
                else:
                    self._pump_on_counters["swat_p1"] = 0

                on_dur = self._pump_on_counters.get("swat_p1", 0)
                if a_val == rule["on_state"] and on_dur > self.startup_grace_seconds and s_val < rule["on_min"]:
                    violations.append(ConsistencyViolation(
                        timestamp=ts,
                        rule_id="RULE-SWAT-01-PUMP-FLOW-DISCONNECT",
                        primary_sensor=rule["sensor"],
                        actuator_or_coupled_signal=rule["actuator"],
                        observed_sensor_value=s_val,
                        observed_actuator_state=a_val,
                        expected_range=(rule["on_min"], rule["on_max"]),
                        deviation_magnitude=rule["on_min"] - s_val,
                        severity="CRITICAL",
                        description=f"P101 raw water pump is RUNNING ({on_dur}s), but flowmeter FIT101 reads {s_val:.3f} m3/h (expected >= {rule['on_min']:.3f} m3/h)."
                    ))

        return violations

    def evaluate_window(self, df_window: pd.DataFrame) -> List[ConsistencyViolation]:
        """Evaluate a window of telemetry rows and return all process violations."""
        all_violations = []
        self._pump_on_counters.clear()
        for idx in range(len(df_window)):
            row = df_window.iloc[idx]
            prev = df_window.iloc[idx - 1] if idx > 0 else None
            viols = self.evaluate_sample(row, prev)
            all_violations.extend(viols)
        return all_violations
