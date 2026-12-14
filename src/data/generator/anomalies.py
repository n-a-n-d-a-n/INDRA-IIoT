"""Deterministic anomaly injection for the synthetic industrial dataset.

Anomalies are injected AFTER the clean process simulation, by perturbing a
copy of the normal dataframe over specific time windows. Ground-truth labels
(`is_anomaly`, `anomaly_type`, `anomaly_id`, ...) are stored in a separate
events table and, optionally, mirrored into label columns on the main frame.

IMPORTANT: these ground-truth columns exist for evaluation only. Training
code for the unsupervised models must never read them as features -- see
`src/data/validation/schema.py` for the enforced separation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

ANOMALY_TYPES = [
    "sudden_spike",
    "sudden_drop",
    "gradual_drift",
    "sensor_bias",
    "sensor_scaling",
    "increased_noise",
    "missing_sensor",
    "stuck_sensor",
    "outlier",
    "correlated_multi_sensor",
    "actuator_malfunction",
    "coordinated_perturbation",
    "distribution_shift",
]

# Sensors that are physically related, used for correlated / coordinated anomalies.
# Keyed by train tag suffix pattern; resolved against actual columns at injection time.
CORRELATED_GROUPS_TEMPLATE = [
    ("FIT_{t}01", "PIT_{t}01"),
    ("FIT_{t}02", "PIT_{t}02", "AIT_{t}01"),
    ("LIT_{t}01", "P_{t}01_SPD", "FIT_{t}01"),
]


@dataclass
class AnomalyEvent:
    anomaly_id: str
    anomaly_type: str
    affected_sensors: List[str]
    start_idx: int
    end_idx: int
    severity: str
    magnitude: float
    start_time: pd.Timestamp
    end_time: pd.Timestamp


class AnomalyInjector:
    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    def _severity_from_magnitude(self, magnitude: float) -> str:
        if magnitude >= 3.0:
            return "high"
        if magnitude >= 1.5:
            return "medium"
        return "low"

    def _pick_window(self, n: int, min_len: int, max_len: int) -> tuple:
        # Clamp requested window lengths to what the dataset can actually hold
        # (relevant for short test/dev datasets where e.g. a 6h drift window
        # doesn't fit into a 20-minute smoke-test run).
        max_len = max(2, min(max_len, n - 1))
        min_len = max(2, min(min_len, max_len))
        length = int(self.rng.integers(min_len, max_len + 1))
        start = int(self.rng.integers(0, max(n - length, 1)))
        return start, start + length

    def _resolve_correlated_group(self, columns: List[str]) -> List[str]:
        trains = sorted({c.split("_")[1] for c in columns if "_" in c and c.split("_")[1].isdigit()})
        if not trains:
            return []
        t = self.rng.choice(trains)
        for group_template in CORRELATED_GROUPS_TEMPLATE:
            candidate = [tag.format(t=t) for tag in group_template]
            if all(c in columns for c in candidate):
                return candidate
        return []

    # ------------------------------------------------------------------
    def inject(
        self,
        df: pd.DataFrame,
        anomaly_types: List[str],
        max_anomaly_fraction: float = 0.08,
        exclude_columns: Optional[List[str]] = None,
    ) -> (pd.DataFrame, pd.DataFrame):
        """Return (corrupted_df, events_df). `df` is not modified in place."""
        exclude_columns = set(exclude_columns or ["timestamp", "operating_mode"])
        sensor_cols = [c for c in df.columns if c not in exclude_columns]
        out = df.copy()
        # Perturbations below add floating-point noise/bias, so promote any
        # integer-typed sensor columns (e.g. binary pump state) to float64
        # first -- otherwise pandas raises on an in-place float write.
        for c in sensor_cols:
            if pd.api.types.is_integer_dtype(out[c]) or pd.api.types.is_bool_dtype(out[c]):
                out[c] = out[c].astype("float64")
        n = len(out)
        out["is_anomaly"] = False
        out["anomaly_type"] = ""
        out["anomaly_id"] = ""

        events: List[AnomalyEvent] = []
        budget = int(n * max_anomaly_fraction)
        used = 0
        # Cap number of events so long dense datasets don't get an unbounded
        # number of tiny anomalies; scale roughly with available budget.
        max_events = max(4, min(60, budget // 200 + 4))

        attempts = 0
        while used < budget and len(events) < max_events and attempts < max_events * 20:
            attempts += 1
            atype = self.rng.choice(anomaly_types)
            event = self._inject_one(out, sensor_cols, atype)
            if event is None:
                continue
            span = event.end_idx - event.start_idx
            if used + span > budget:
                continue
            used += span
            events.append(event)
            mask = slice(event.start_idx, event.end_idx)
            out.loc[out.index[mask], "is_anomaly"] = True
            existing = out.loc[out.index[mask], "anomaly_type"]
            out.loc[out.index[mask], "anomaly_type"] = existing.apply(
                lambda s, t=event.anomaly_type: (s + "," + t) if s else t
            )
            existing_id = out.loc[out.index[mask], "anomaly_id"]
            out.loc[out.index[mask], "anomaly_id"] = existing_id.apply(
                lambda s, i=event.anomaly_id: (s + "," + i) if s else i
            )

        events_df = pd.DataFrame(
            [
                {
                    "anomaly_id": e.anomaly_id,
                    "anomaly_type": e.anomaly_type,
                    "affected_sensor": ",".join(e.affected_sensors),
                    "severity": e.severity,
                    "magnitude": e.magnitude,
                    "start_time": e.start_time,
                    "end_time": e.end_time,
                    "start_idx": e.start_idx,
                    "end_idx": e.end_idx,
                }
                for e in events
            ]
        )
        return out, events_df

    # ------------------------------------------------------------------
    def _inject_one(self, out: pd.DataFrame, sensor_cols: List[str], atype: str) -> Optional[AnomalyEvent]:
        n = len(out)
        numeric_cols = [c for c in sensor_cols if pd.api.types.is_numeric_dtype(out[c])]
        if not numeric_cols:
            return None

        if atype == "sudden_spike":
            col = self.rng.choice(numeric_cols)
            start, end = self._pick_window(n, 5, 60)
            magnitude = float(self.rng.uniform(3.0, 6.0))
            std = out[col].std() or 1.0
            out.loc[out.index[start:end], col] += magnitude * std
            return self._event("sudden_spike", [col], start, end, magnitude, out)

        if atype == "sudden_drop":
            col = self.rng.choice(numeric_cols)
            start, end = self._pick_window(n, 5, 60)
            magnitude = float(self.rng.uniform(3.0, 6.0))
            std = out[col].std() or 1.0
            out.loc[out.index[start:end], col] -= magnitude * std
            return self._event("sudden_drop", [col], start, end, magnitude, out)

        if atype == "gradual_drift":
            col = self.rng.choice(numeric_cols)
            start, end = self._pick_window(n, 3600, min(21600, n - 1))  # 1h-6h
            std = out[col].std() or 1.0
            span = end - start
            ramp = np.linspace(0, 1, span) ** 1.0
            rate_per_hour = float(self.rng.uniform(0.02, 0.05))  # ~2-5%/hour
            total_pct = rate_per_hour * (span / 3600.0)
            magnitude = total_pct * abs(out[col].mean()) / std if std else 1.0
            drift = ramp * total_pct * out[col].iloc[start:end].mean()
            out.loc[out.index[start:end], col] += drift
            return self._event("gradual_drift", [col], start, end, float(magnitude), out)

        if atype == "sensor_bias":
            col = self.rng.choice(numeric_cols)
            start, end = self._pick_window(n, 300, 3600)
            std = out[col].std() or 1.0
            bias = float(self.rng.uniform(1.5, 3.0)) * std * self.rng.choice([-1, 1])
            out.loc[out.index[start:end], col] += bias
            return self._event("sensor_bias", [col], start, end, abs(bias) / std, out)

        if atype == "sensor_scaling":
            col = self.rng.choice(numeric_cols)
            start, end = self._pick_window(n, 300, 3600)
            alpha = float(self.rng.choice([0.5, 0.6, 0.7, 1.3, 1.5, 1.8]))
            out.loc[out.index[start:end], col] *= alpha
            return self._event("sensor_scaling", [col], start, end, abs(alpha - 1.0) * 3, out)

        if atype == "increased_noise":
            col = self.rng.choice(numeric_cols)
            start, end = self._pick_window(n, 300, 3600)
            std = out[col].std() or 1.0
            factor = float(self.rng.uniform(4.0, 8.0))
            extra_noise = self.rng.normal(0, std * (factor - 1), size=end - start)
            out.loc[out.index[start:end], col] += extra_noise
            return self._event("increased_noise", [col], start, end, factor, out)

        if atype == "missing_sensor":
            col = self.rng.choice(numeric_cols)
            start, end = self._pick_window(n, 30, 900)
            out.loc[out.index[start:end], col] = np.nan
            return self._event("missing_sensor", [col], start, end, 1.0, out)

        if atype == "stuck_sensor":
            col = self.rng.choice(numeric_cols)
            start, end = self._pick_window(n, 300, 3600)
            stuck_value = out[col].iloc[start]
            out.loc[out.index[start:end], col] = stuck_value
            return self._event("stuck_sensor", [col], start, end, 1.0, out)

        if atype == "outlier":
            col = self.rng.choice(numeric_cols)
            n_outliers = int(self.rng.integers(1, 5))
            idxs = self.rng.choice(np.arange(n), size=n_outliers, replace=False)
            std = out[col].std() or 1.0
            start, end = int(idxs.min()), int(idxs.max()) + 1
            for i in idxs:
                out.loc[out.index[i], col] += float(self.rng.choice([-1, 1])) * std * self.rng.uniform(5, 9)
            return self._event("outlier", [col], start, end, 6.0, out)

        if atype == "correlated_multi_sensor":
            group = self._resolve_correlated_group(numeric_cols)
            if not group:
                return None
            start, end = self._pick_window(n, 60, 1800)
            magnitude = float(self.rng.uniform(2.0, 4.0))
            for col in group:
                std = out[col].std() or 1.0
                out.loc[out.index[start:end], col] += magnitude * std * self.rng.choice([-1, 1])
            return self._event("correlated_multi_sensor", group, start, end, magnitude, out)

        if atype == "actuator_malfunction":
            actuator_cols = [c for c in numeric_cols if c.startswith(("P_", "MV_")) and "SPD" not in c]
            candidates = [c for c in actuator_cols if c.startswith("MV_")] or actuator_cols
            if not candidates:
                return None
            col = self.rng.choice(candidates)
            start, end = self._pick_window(n, 120, 1800)
            stuck_value = out[col].iloc[start]
            out.loc[out.index[start:end], col] = stuck_value  # actuator freezes / fails to respond
            return self._event("actuator_malfunction", [col], start, end, 1.0, out)

        if atype == "coordinated_perturbation":
            group = self._resolve_correlated_group(numeric_cols)
            if not group:
                return None
            start, end = self._pick_window(n, 120, 1200)
            for col in group:
                std = out[col].std() or 1.0
                direction = self.rng.choice([-1, 1])
                magnitude = float(self.rng.uniform(2.5, 5.0))
                out.loc[out.index[start:end], col] += direction * magnitude * std
            return self._event("coordinated_perturbation", group, start, end, 4.0, out)

        if atype == "distribution_shift":
            col = self.rng.choice(numeric_cols)
            start, end = self._pick_window(n, 3600, min(14400, n - 1))
            std = out[col].std() or 1.0
            shift = float(self.rng.uniform(1.5, 3.0)) * std
            scale = float(self.rng.uniform(1.3, 2.0))
            segment = out[col].iloc[start:end]
            out.loc[out.index[start:end], col] = segment.mean() + (segment - segment.mean()) * scale + shift
            return self._event("distribution_shift", [col], start, end, shift / std, out)

        return None

    def _event(self, atype, cols, start, end, magnitude, out) -> AnomalyEvent:
        # Derived from this injector's own seeded RNG (not uuid4) so that the
        # entire injection process -- including IDs -- is deterministic given
        # a seed, which the reproducibility requirements of the project rely on.
        anomaly_id = "".join(self.rng.choice(list("0123456789abcdef"), size=8))
        return AnomalyEvent(
            anomaly_id=anomaly_id,
            anomaly_type=atype,
            affected_sensors=cols,
            start_idx=start,
            end_idx=end,
            severity=self._severity_from_magnitude(magnitude),
            magnitude=float(magnitude),
            start_time=out["timestamp"].iloc[start],
            end_time=out["timestamp"].iloc[min(end, len(out) - 1)],
        )
