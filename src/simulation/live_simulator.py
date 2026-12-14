"""Stateful, step-based industrial process simulator (Phase 8A).

Provides a deterministic, stateful, physically-grounded simulation of a 
multi-train water treatment process with tanks, pumps, valves, flow, pressure, 
chemical dosing, and ambient dynamics.

Physical Architecture:
    Inflow -> Level Control Valve -> Tank -> Feed Pump -> Discharge Pipe -> 
    Control Valve -> Chemical Dosing -> Output Flow -> Header

Features:
- Conservation of mass: dL/dt = (Q_in - Q_out) / A
- Actuator constraints: Pump acceleration/deceleration response time constant
- Tank level limits: Clamped to [0.0, 100.0] with low-level interlock protection
- Operator actuation: Pump speed [0.0, 1.0], pump state {0, 1}, valve position [0.0, 100.0]
- Reproducible seeding and reset functionality
- Distinction between true physical state and generated telemetry observations
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class TrainPhysicalState:
    """True underlying physical state of a single process train."""
    tank_level: float = 55.0       # Liquid level in tank [%] (0 - 100)
    pump_state: int = 1            # Commanded pump power status {0 = OFF, 1 = ON}
    pump_speed: float = 0.55       # Actual mechanical pump rotational speed [0.0 - 1.0]
    pump_target_speed: float = 0.55# Setpoint target speed commanded by operator [0.0 - 1.0]
    valve_pos: float = 65.0        # Control valve opening position [%] (0 - 100)
    valve_target_pos: float = 65.0 # Commanded valve setpoint [%] (0 - 100)
    flow_1: float = 23.1           # Discharge flow immediately after pump [m3/h]
    pressure_1: float = 3.86       # Line pressure after pump [bar]
    flow_2: float = 15.01          # Downstream flow after control valve [m3/h]
    pressure_2: float = 3.12       # Pressure after dosing/valve stage [bar]
    dosing_conc: float = 4.71      # Active chemical dosing concentration [mg/L]
    dosing_setpoint: float = 5.0   # Target chemical dosing concentration [mg/L]
    temperature: float = 26.47     # Process liquid temperature [deg C]
    water_quality: float = 93.5    # Output water quality compliance index [0 - 100]

    # Physical fault overrides (internal mechanical state)
    pump_mechanical_failed: bool = False
    valve_mechanically_stuck: bool = False
    stuck_valve_position: float = 65.0
    pipe_leak_rate: float = 0.0    # Extra lost mass flow [m3/h]


class LiveIndustrialSimulator:
    """Stateful industrial process simulator operating in discrete timesteps.
    
    Produces observations matching the 26 standard ICS sensor tags:
    - Shared/Header: FIT_000, PIT_000, TIT_000, AIT_000
    - Train 1: LIT_101, P_101, P_101_SPD, FIT_101, PIT_101, MV_101, 
               FIT_102, AIT_101, PIT_102, TIT_101, AIT_102
    - Train 2: LIT_201, P_201, P_201_SPD, FIT_201, PIT_201, MV_201, 
               FIT_202, AIT_202, PIT_202, TIT_201, AIT_202
    """

    FEATURE_NAMES = [
        "FIT_000", "PIT_000", "TIT_000", "AIT_000",
        "LIT_101", "P_101", "P_101_SPD", "FIT_101", "PIT_101", "MV_101",
        "FIT_102", "AIT_101", "PIT_102", "TIT_101", "AIT_102",
        "LIT_201", "P_201", "P_201_SPD", "FIT_201", "PIT_201", "MV_201",
        "FIT_202", "AIT_201", "PIT_202", "TIT_201", "AIT_202"
    ]

    def __init__(
        self,
        n_trains: int = 2,
        seed: int = 42,
        ambient_noise_std: float = 0.02,
        enable_noise: bool = True
    ):
        self.n_trains = n_trains
        self.initial_seed = seed
        self.ambient_noise_std = ambient_noise_std
        self.enable_noise = enable_noise

        self.rng = np.random.default_rng(seed)
        self.current_time_s: float = 0.0
        self.step_count: int = 0

        # Physical constants & dynamics parameters
        self.pump_tau: float = 5.0     # Time constant for pump acceleration [s]
        self.valve_tau: float = 3.0    # Time constant for valve actuation [s]
        self.tank_area: float = 40.0   # Effective tank capacity scaling
        self.max_flow: float = 42.0    # Max design flow rate per train [m3/h]

        # Shared environmental state
        self.ambient_temp_base: float = 22.0
        self.raw_quality_base: float = 70.0

        # Train physical states
        self.trains: List[TrainPhysicalState] = []
        self.reset(seed)

    def reset(self, seed: Optional[int] = None) -> Dict[str, float]:
        """Reset the simulator to reproducible initial conditions."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        else:
            self.rng = np.random.default_rng(self.initial_seed)

        self.current_time_s = 0.0
        self.step_count = 0
        self.ambient_temp_base = 22.0
        self.raw_quality_base = 70.0

        self.trains = []
        for _ in range(self.n_trains):
            self.trains.append(TrainPhysicalState(
                tank_level=55.0,
                pump_state=1,
                pump_speed=0.55,
                pump_target_speed=0.55,
                valve_pos=65.0,
                valve_target_pos=65.0,
                flow_1=23.1,
                pressure_1=3.86,
                flow_2=15.01,
                pressure_2=3.12,
                dosing_conc=4.71,
                dosing_setpoint=5.0,
                temperature=26.47,
                water_quality=93.5,
                pump_mechanical_failed=False,
                valve_mechanically_stuck=False,
                stuck_valve_position=65.0,
                pipe_leak_rate=0.0
            ))

        return self.get_telemetry()

    # -------------------------------------------------------------------------
    # Operator Controls (Actuation Interfaces)
    # -------------------------------------------------------------------------

    def set_pump_speed(self, speed: float, train_idx: int = 0) -> None:
        """Set commanded pump target speed in range [0.0, 1.0]."""
        if 0 <= train_idx < self.n_trains:
            clamped = float(np.clip(speed, 0.0, 1.0))
            self.trains[train_idx].pump_target_speed = clamped
            if clamped > 0.02:
                self.trains[train_idx].pump_state = 1
            else:
                self.trains[train_idx].pump_state = 0

    def toggle_pump(self, state: Optional[int] = None, train_idx: int = 0) -> None:
        """Toggle pump power state {0 = OFF, 1 = ON}."""
        if 0 <= train_idx < self.n_trains:
            tr = self.trains[train_idx]
            if state is not None:
                tr.pump_state = 1 if state else 0
            else:
                tr.pump_state = 1 if tr.pump_state == 0 else 0

            if tr.pump_state == 0:
                tr.pump_target_speed = 0.0
            else:
                if tr.pump_target_speed < 0.1:
                    tr.pump_target_speed = 0.55

    def set_valve_position(self, pos: float, train_idx: int = 0) -> None:
        """Set commanded valve target position in range [0.0, 100.0] %."""
        if 0 <= train_idx < self.n_trains:
            self.trains[train_idx].valve_target_pos = float(np.clip(pos, 0.0, 100.0))

    # -------------------------------------------------------------------------
    # Step Execution (Physics Update)
    # -------------------------------------------------------------------------

    def _sample_noise(self, scale: float) -> float:
        """Return gaussian noise sample if noise is enabled."""
        if not self.enable_noise:
            return 0.0
        return float(self.rng.normal(0.0, scale))

    def step(self, dt: float = 1.0) -> Dict[str, float]:
        """Advance physical process by dt seconds and return current telemetry.
        
        Args:
            dt: Timestep duration in seconds (must be positive).
            
        Returns:
            Dictionary mapping all 26 feature tags to their current numeric values.
        """
        if dt <= 0:
            raise ValueError(f"Step delta time dt must be positive, got {dt}")

        self.current_time_s += dt
        self.step_count += 1

        # 1. Update shared environmental signals
        day_frac = (self.current_time_s % 86400.0) / 86400.0
        ambient_temp = (
            self.ambient_temp_base 
            + 3.0 * math.sin(2.0 * math.pi * day_frac - math.pi / 2.0)
            + self._sample_noise(0.05)
        )
        self.raw_quality_base = float(np.clip(
            self.raw_quality_base + self._sample_noise(0.01), 55.0, 85.0
        ))
        raw_quality = self.raw_quality_base + self._sample_noise(0.2)

        # 2. Update each train physics
        for tr in self.trains:
            # Mechanical pump speed transition
            target_speed = 0.0 if (tr.pump_state == 0 or tr.pump_mechanical_failed) else tr.pump_target_speed
            alpha_pump = min(1.0, dt / self.pump_tau)
            tr.pump_speed += (target_speed - tr.pump_speed) * alpha_pump
            if abs(tr.pump_speed - target_speed) < 0.03:
                tr.pump_speed = target_speed
            tr.pump_speed = float(np.clip(tr.pump_speed + self._sample_noise(0.001), 0.0, 1.0))
            if tr.pump_speed < 0.01:
                tr.pump_speed = 0.0

            # Mechanical valve actuation
            target_valve = tr.stuck_valve_position if tr.valve_mechanically_stuck else tr.valve_target_pos
            alpha_valve = min(1.0, dt / self.valve_tau)
            tr.valve_pos += (target_valve - tr.valve_pos) * alpha_valve
            if abs(tr.valve_pos - target_valve) < 0.2:
                tr.valve_pos = target_valve
            tr.valve_pos = float(np.clip(tr.valve_pos + self._sample_noise(0.05), 0.0, 100.0))
            if tr.valve_pos < 0.01:
                tr.valve_pos = 0.0

            # Tank Mass Balance:
            # Inflow governed by inlet proportional float controller around setpoint 55.0%
            level_setpoint = 55.0
            inflow = 4.5 + 0.35 * (level_setpoint - tr.tank_level) + self._sample_noise(0.05)
            inflow = float(np.clip(inflow, 0.0, 12.0))

            # Outflow drawn by feed pump
            effective_speed = tr.pump_speed * float(np.clip(tr.tank_level / 15.0, 0.0, 1.0))
            outflow = effective_speed * 9.0

            # Mass balance update: dL/dt = (Q_in - Q_out) / A
            delta_level = (inflow - outflow) * (dt / self.tank_area)
            tr.tank_level += delta_level
            tr.tank_level = float(np.clip(tr.tank_level + self._sample_noise(0.02), 0.0, 100.0))

            # Re-evaluate effective speed with updated tank level
            effective_speed = tr.pump_speed * float(np.clip(tr.tank_level / 15.0, 0.0, 1.0))

            # Flow after pump
            if effective_speed < 0.001:
                tr.flow_1 = 0.0
            else:
                flow_1 = effective_speed * self.max_flow + self._sample_noise(0.2)
                tr.flow_1 = max(0.0, flow_1)

            # Pressure after pump
            pressure_1 = 1.0 + effective_speed * 5.2 + self._sample_noise(0.03)
            tr.pressure_1 = max(0.0, pressure_1)

            # Downstream flow after control valve (accounting for possible pipe leakage)
            if tr.valve_pos < 0.001 or tr.flow_1 < 0.001:
                tr.flow_2 = 0.0
            else:
                flow_2 = tr.flow_1 * (tr.valve_pos / 100.0) - tr.pipe_leak_rate + self._sample_noise(0.15)
                tr.flow_2 = max(0.0, flow_2)

            # Chemical dosing tracks downstream flow
            dosing_conc = tr.dosing_setpoint * (0.6 + 0.4 * (tr.flow_2 / self.max_flow)) + self._sample_noise(0.03)
            tr.dosing_conc = max(0.0, dosing_conc)

            # Downstream pressure after dosing/valve
            pressure_2 = tr.pressure_1 * 0.85 * (tr.valve_pos / 100.0) - 0.02 * tr.dosing_conc + self._sample_noise(0.02)
            tr.pressure_2 = max(0.1, pressure_2)

            # Process liquid temperature
            tr.temperature = ambient_temp + effective_speed * 4.5 + self._sample_noise(0.05)

            # Water quality compliance index
            flow_error = abs(tr.flow_2 - 0.55 * self.max_flow) / self.max_flow
            dosing_error = abs(tr.dosing_conc - tr.dosing_setpoint) / max(tr.dosing_setpoint, 1e-3)
            quality = 95.0 - 30.0 * flow_error - 15.0 * dosing_error + self._sample_noise(0.2)
            tr.water_quality = float(np.clip(quality, 0.0, 100.0))

        return self.get_telemetry()

    # -------------------------------------------------------------------------
    # Telemetry and State Extraction
    # -------------------------------------------------------------------------

    def get_telemetry(self) -> Dict[str, float]:
        """Extract current observation vector mapped strictly to the 26 sensor tags."""
        telemetry: Dict[str, float] = {}

        # Derived shared/header channels
        total_flow = sum(tr.flow_2 for tr in self.trains)
        avg_pressure = float(np.mean([tr.pressure_2 for tr in self.trains])) if self.trains else 1.0
        day_frac = (self.current_time_s % 86400.0) / 86400.0
        amb_temp = self.ambient_temp_base + 3.0 * math.sin(2.0 * math.pi * day_frac - math.pi / 2.0)

        telemetry["FIT_000"] = float(round(total_flow, 3))
        telemetry["PIT_000"] = float(round(avg_pressure, 3))
        telemetry["TIT_000"] = float(round(amb_temp, 2))
        telemetry["AIT_000"] = float(round(self.raw_quality_base, 2))

        # Train 1 & Train 2 channels
        for i, tr in enumerate(self.trains):
            prefix = str(i + 1)
            telemetry[f"LIT_{prefix}01"] = float(round(tr.tank_level, 2))
            telemetry[f"P_{prefix}01"] = float(tr.pump_state)
            telemetry[f"P_{prefix}01_SPD"] = float(round(tr.pump_speed, 3))
            telemetry[f"FIT_{prefix}01"] = float(round(tr.flow_1, 3))
            telemetry[f"PIT_{prefix}01"] = float(round(tr.pressure_1, 3))
            telemetry[f"MV_{prefix}01"] = float(round(tr.valve_pos, 2))
            telemetry[f"FIT_{prefix}02"] = float(round(tr.flow_2, 3))
            telemetry[f"AIT_{prefix}01"] = float(round(tr.dosing_conc, 2))
            telemetry[f"PIT_{prefix}02"] = float(round(tr.pressure_2, 3))
            telemetry[f"TIT_{prefix}01"] = float(round(tr.temperature, 2))
            telemetry[f"AIT_{prefix}02"] = float(round(tr.water_quality, 2))

        return telemetry

    def get_state(self) -> Dict[str, Any]:
        """Return full internal physical state dictionary."""
        return {
            "current_time_s": self.current_time_s,
            "step_count": self.step_count,
            "trains": [asdict(tr) for tr in self.trains]
        }
