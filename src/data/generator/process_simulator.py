"""Synthetic industrial process simulator.

Simulates a simplified multi-train water-treatment-like process:

    Raw Water -> Tank -> Pump -> Flow -> Pressure -> Chemical Dosing -> Treatment -> Output

The plant is modeled as `n_trains` parallel, structurally-identical process
trains (so we can reach 50-100+ sensor/actuator channels without generating
independent random noise columns), plus a handful of shared/header sensors.

Each train exposes these tags (mirroring real ICS naming conventions such as
those used in SWaT/WADI):

    LIT_<t>01   tank level                      [%%]
    P_<t>01     feed pump state                 {0,1}
    P_<t>01_SPD feed pump speed (actuator)       [0-1]
    FIT_<t>01   flow after pump                  [m3/h]
    PIT_<t>01   pressure after pump              [bar]
    MV_<t>01    control valve position (actuator)[0-100 %%]
    FIT_<t>02   flow after valve                 [m3/h]
    AIT_<t>01   chemical dosing concentration    [mg/L]
    PIT_<t>02   pressure after dosing stage      [bar]
    TIT_<t>01   process temperature              [deg C]
    AIT_<t>02   output water quality index       [0-100]

Shared/header sensors:
    TIT_000     ambient temperature              [deg C]
    AIT_000     raw water quality index          [0-100]
    FIT_000     total plant output flow          [m3/h]
    PIT_000     header pressure                  [bar]

The simulation is deterministic given a seed and produces one row per
timestep. Anomaly injection is handled separately in `anomalies.py` so that
"what normal looks like" and "how we corrupt it" stay clearly decoupled.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
import pandas as pd

VALID_MODES = [
    "startup",
    "normal",
    "low_load",
    "medium_load",
    "high_load",
    "shutdown",
    "transition",
]

# Target load factor (0-1) that each regime drives pumps toward.
MODE_TARGET_LOAD = {
    "startup": 0.0,       # handled specially: ramps 0 -> normal target over the segment
    "normal": 0.55,
    "low_load": 0.30,
    "medium_load": 0.70,
    "high_load": 0.92,
    "shutdown": 0.0,      # handled specially: ramps current -> 0 over the segment
    "transition": None,   # handled specially: ramps between neighboring segment targets
}


def _parse_duration_to_seconds(s: str) -> int:
    s = s.strip().lower()
    unit = s[-1]
    value = float(s[:-1])
    if unit == "s":
        return int(value)
    if unit == "m":
        return int(value * 60)
    if unit == "h":
        return int(value * 3600)
    if unit == "d":
        return int(value * 86400)
    raise ValueError(f"Unrecognized duration string: {s}")


@dataclass
class RegimeSegment:
    mode: str
    duration_s: int


@dataclass
class RegimeSchedule:
    segments: List[RegimeSegment]

    @classmethod
    def from_config(cls, schedule_cfg: List[Tuple[str, str]]) -> "RegimeSchedule":
        segs = []
        for mode, dur in schedule_cfg:
            if mode not in VALID_MODES:
                raise ValueError(f"Unknown operating mode: {mode}")
            segs.append(RegimeSegment(mode=mode, duration_s=_parse_duration_to_seconds(dur)))
        return cls(segments=segs)

    def total_seconds(self) -> int:
        return sum(s.duration_s for s in self.segments)

    def mode_and_target_at(self, t: int) -> Tuple[str, float, float]:
        """Return (mode, load_target, progress_fraction_within_segment) for
        simulation second `t`, looping the schedule if `t` exceeds its length.
        """
        total = self.total_seconds()
        t = t % total
        cursor = 0
        for i, seg in enumerate(self.segments):
            if cursor <= t < cursor + seg.duration_s:
                progress = (t - cursor) / max(seg.duration_s, 1)
                prev_target = MODE_TARGET_LOAD[self.segments[i - 1].mode] if i > 0 else 0.5
                next_target = (
                    MODE_TARGET_LOAD[self.segments[(i + 1) % len(self.segments)].mode]
                )
                if seg.mode == "startup":
                    target = progress * (next_target if next_target is not None else 0.55)
                elif seg.mode == "shutdown":
                    target = (1 - progress) * (prev_target if prev_target is not None else 0.55)
                elif seg.mode == "transition":
                    p0 = prev_target if prev_target is not None else 0.55
                    p1 = next_target if next_target is not None else 0.55
                    target = p0 + progress * (p1 - p0)
                else:
                    target = MODE_TARGET_LOAD[seg.mode]
                return seg.mode, float(target), float(progress)
            cursor += seg.duration_s
        # Should not happen, but fall back to the last segment.
        last = self.segments[-1]
        return last.mode, float(MODE_TARGET_LOAD.get(last.mode, 0.5) or 0.5), 1.0


@dataclass
class TrainState:
    """Mutable simulation state for one process train (carried between steps)."""

    tank_level: float = 55.0     # percent
    pump_speed: float = 0.5      # 0-1, low-pass filtered toward target load
    valve_pos: float = 60.0      # 0-100 percent
    dosing_setpoint: float = 5.0 # mg/L nominal


class ProcessSimulator:
    """Generates one long, coherent, multi-train industrial time series."""

    def __init__(
        self,
        n_trains: int,
        duration_s: int,
        freq_s: int = 1,
        seed: int = 42,
        ambient_noise_std: float = 0.02,
        regime_schedule: RegimeSchedule = None,
    ):
        self.n_trains = n_trains
        self.duration_s = duration_s
        self.freq_s = freq_s
        self.rng = np.random.default_rng(seed)
        self.ambient_noise_std = ambient_noise_std
        self.regime_schedule = regime_schedule
        self.train_states = [TrainState() for _ in range(n_trains)]

        # Slowly-varying shared environmental signals (random-walk + diurnal-ish cycle).
        self._ambient_base = 22.0
        self._raw_quality_base = 70.0

    # ------------------------------------------------------------------
    def train_tags(self, t: int) -> List[str]:
        # Matches ICS-style tag naming (e.g. FIT_101, LIT_301): the train
        # number followed by a two-digit instance number, e.g. train 3,
        # instance 01 -> "301".
        idx = str(t)
        return [
            f"LIT_{idx}01",
            f"P_{idx}01",
            f"P_{idx}01_SPD",
            f"FIT_{idx}01",
            f"PIT_{idx}01",
            f"MV_{idx}01",
            f"FIT_{idx}02",
            f"AIT_{idx}01",
            f"PIT_{idx}02",
            f"TIT_{idx}01",
            f"AIT_{idx}02",
        ]

    def all_sensor_names(self) -> List[str]:
        names: List[str] = ["TIT_000", "AIT_000", "FIT_000", "PIT_000"]
        for t in range(1, self.n_trains + 1):
            names.extend(self.train_tags(t))
        return names

    def actuator_names(self) -> List[str]:
        """Subset of tags that represent actuator/control setpoints rather than sensed values."""
        acts = []
        for t in range(1, self.n_trains + 1):
            idx = str(t)
            acts.extend([f"P_{idx}01", f"P_{idx}01_SPD", f"MV_{idx}01"])
        return acts

    # ------------------------------------------------------------------
    def _step_shared(self, t: int) -> dict:
        noise = self.rng.normal
        # Slow diurnal-like drift in ambient temperature using a long sine + random walk.
        day_frac = (t % 86400) / 86400.0
        ambient = (
            self._ambient_base
            + 3.0 * np.sin(2 * np.pi * day_frac - np.pi / 2)
            + noise(0, 0.15)
        )
        self._raw_quality_base += noise(0, 0.01)
        self._raw_quality_base = float(np.clip(self._raw_quality_base, 55, 85))
        raw_quality = self._raw_quality_base + noise(0, 0.5)
        return {"TIT_000": ambient, "AIT_000": raw_quality}

    def _step_train(self, t: int, train_idx: int, mode: str, load_target: float) -> dict:
        st = self.train_states[train_idx]
        noise = self.rng.normal
        idx = str(train_idx + 1)

        # Pump speed low-pass-filters toward the regime's load target (actuator, smooth).
        tau = 120.0  # seconds, response time constant
        st.pump_speed += (load_target - st.pump_speed) * (self.freq_s / tau)
        st.pump_speed = float(np.clip(st.pump_speed + noise(0, 0.003), 0.0, 1.0))
        pump_state = 1 if st.pump_speed > 0.03 else 0

        # Tank level: a level-controlled inlet valve (proportional controller
        # around a 55% setpoint) supplies raw water; the feed pump draws it
        # down. This keeps the tank in a realistic equilibrium band instead
        # of saturating, while still correlating with pump speed changes.
        level_setpoint = 55.0
        inflow = 4.5 + 0.35 * (level_setpoint - st.tank_level) + noise(0, 0.05)
        inflow = float(np.clip(inflow, 0.0, 12.0))
        outflow = st.pump_speed * 9.0
        st.tank_level += (inflow - outflow) * (self.freq_s / 60.0)
        st.tank_level = float(np.clip(st.tank_level + noise(0, 0.05), 5.0, 98.0))

        # Feed pump reduces effective speed if tank runs low (protective interlock behavior).
        effective_speed = st.pump_speed * float(np.clip(st.tank_level / 20.0, 0.0, 1.0))

        flow_1 = effective_speed * 42.0 + noise(0, 0.4)  # m3/h after pump
        flow_1 = max(flow_1, 0.0)
        pressure_1 = 1.0 + effective_speed * 5.2 + noise(0, 0.05)

        # Valve modulates around a setpoint that tracks the regime's target opening.
        valve_target = 40.0 + load_target * 45.0
        st.valve_pos += (valve_target - st.valve_pos) * (self.freq_s / 90.0) + noise(0, 0.3)
        st.valve_pos = float(np.clip(st.valve_pos, 5.0, 100.0))

        flow_2 = flow_1 * (st.valve_pos / 100.0) + noise(0, 0.3)
        flow_2 = max(flow_2, 0.0)

        # Chemical dosing tracks flow (dose proportional to flow, a common ICS control law).
        st.dosing_setpoint += noise(0, 0.02)
        st.dosing_setpoint = float(np.clip(st.dosing_setpoint, 3.0, 8.0))
        dosing_conc = st.dosing_setpoint * (0.6 + 0.4 * (flow_2 / 42.0)) + noise(0, 0.05)

        pressure_2 = pressure_1 * 0.85 - 0.02 * dosing_conc + noise(0, 0.04)
        pressure_2 = max(pressure_2, 0.1)

        temp = 24.0 + effective_speed * 4.5 + noise(0, 0.1)

        # Output quality: best when flow is near design point and dosing tracks flow well.
        flow_error = abs(flow_2 - 0.55 * 42.0) / 42.0
        dosing_error = abs(dosing_conc - st.dosing_setpoint) / max(st.dosing_setpoint, 1e-3)
        quality = 95.0 - 30.0 * flow_error - 15.0 * dosing_error + noise(0, 0.4)
        quality = float(np.clip(quality, 0.0, 100.0))

        return {
            f"LIT_{idx}01": st.tank_level,
            f"P_{idx}01": pump_state,
            f"P_{idx}01_SPD": st.pump_speed,
            f"FIT_{idx}01": flow_1,
            f"PIT_{idx}01": pressure_1,
            f"MV_{idx}01": st.valve_pos,
            f"FIT_{idx}02": flow_2,
            f"AIT_{idx}01": dosing_conc,
            f"PIT_{idx}02": pressure_2,
            f"TIT_{idx}01": temp,
            f"AIT_{idx}02": quality,
        }

    # ------------------------------------------------------------------
    def generate(self) -> pd.DataFrame:
        n_steps = self.duration_s // self.freq_s
        rows = []
        modes = []
        for step in range(n_steps):
            t = step * self.freq_s
            mode, load_target, _progress = self.regime_schedule.mode_and_target_at(t)
            row = {}
            row.update(self._step_shared(t))
            for train_idx in range(self.n_trains):
                row.update(self._step_train(t, train_idx, mode, load_target))
            rows.append(row)
            modes.append(mode)

        df = pd.DataFrame(rows)
        # Header/shared derived channels computed post-hoc from train outputs.
        train_flow_cols = [c for c in df.columns if c.startswith("FIT_") and c.endswith("02")]
        train_pressure_cols = [c for c in df.columns if c.startswith("PIT_") and c.endswith("02")]
        df.insert(0, "FIT_000", df[train_flow_cols].sum(axis=1))
        df.insert(1, "PIT_000", df[train_pressure_cols].mean(axis=1))

        timestamps = pd.date_range("2026-01-01", periods=n_steps, freq=f"{self.freq_s}s")
        df.insert(0, "timestamp", timestamps)
        df.insert(1, "operating_mode", modes)
        return df
