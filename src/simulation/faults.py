"""Interactive fault injection module for INDRA-IIoT live simulation (Phase 8B).

Explicitly decouples:
1. Physical Faults: Directly manipulate physical components, altering process dynamics
   (e.g., pump mechanical trip, valve frozen in place, physical pipe leak).
2. Observation-Layer Faults: Intercept and corrupt telemetry signals at the sensor or
   communications layer without modifying the underlying physical process ground truth
   (e.g., frozen sensor reading, calibration bias, sensor drift, flow spoofing).

Features:
- Unique fault IDs with structured activation and removal
- Duration limits or indefinite latching until manual operator reset
- Non-destructive removal: restoring normal behavior without state corruption
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

from src.simulation.live_simulator import LiveIndustrialSimulator


class FaultCategory(str, Enum):
    PHYSICAL = "PHYSICAL"
    OBSERVATION = "OBSERVATION"


class FaultType(str, Enum):
    # Physical Faults
    PUMP_TRIP = "PUMP_TRIP"
    VALVE_STUCK = "VALVE_STUCK"
    PIPE_LEAK = "PIPE_LEAK"

    # Observation-Layer Faults
    SENSOR_STUCK = "SENSOR_STUCK"
    SENSOR_BIAS = "SENSOR_BIAS"
    SENSOR_DRIFT = "SENSOR_DRIFT"
    SENSOR_SPIKE = "SENSOR_SPIKE"
    FLOW_METER_SPOOFING = "FLOW_METER_SPOOFING"


@dataclass
class InjectedFault:
    """Descriptor for an active or scheduled fault."""
    fault_id: str
    fault_type: FaultType
    target: str                           # Channel tag (e.g. 'FIT_101', 'P_101') or train ('train_1')
    category: FaultCategory = FaultCategory.OBSERVATION
    params: Dict[str, Any] = field(default_factory=dict)
    active: bool = True
    start_sim_time: float = 0.0           # Simulation time when fault was activated
    duration_s: Optional[float] = None    # None = indefinite until removed
    description: str = ""

    def is_expired(self, current_sim_time: float) -> bool:
        if self.duration_s is None:
            return False
        return (current_sim_time - self.start_sim_time) >= self.duration_s


class FaultInjector:
    """Manages active physical and observation faults for the live simulation."""

    def __init__(self):
        self.active_faults: Dict[str, InjectedFault] = {}
        self.fault_history: List[Dict[str, Any]] = []

    def inject_fault(
        self,
        fault_type: FaultType,
        target: str,
        params: Optional[Dict[str, Any]] = None,
        duration_s: Optional[float] = None,
        description: str = "",
        current_sim_time: float = 0.0
    ) -> str:
        """Create and activate a new fault."""
        if params is None:
            params = {}

        # Determine category based on type
        if fault_type in (FaultType.PUMP_TRIP, FaultType.VALVE_STUCK, FaultType.PIPE_LEAK):
            category = FaultCategory.PHYSICAL
        else:
            category = FaultCategory.OBSERVATION

        fault_id = f"FAULT-{fault_type.value}-{int(time.time()*1000)%100000}"

        fault = InjectedFault(
            fault_id=fault_id,
            fault_type=fault_type,
            target=target,
            category=category,
            params=params,
            active=True,
            start_sim_time=current_sim_time,
            duration_s=duration_s,
            description=description or f"{fault_type.value} on {target}"
        )

        self.active_faults[fault_id] = fault
        self.fault_history.append({
            "action": "INJECT",
            "sim_time": current_sim_time,
            "fault": asdict(fault)
        })
        return fault_id

    def remove_fault(self, fault_id: str, simulator: Optional[LiveIndustrialSimulator] = None, current_sim_time: float = 0.0) -> bool:
        """Deactivate and remove a fault, restoring normal operation."""
        if fault_id in self.active_faults:
            fault = self.active_faults.pop(fault_id)
            fault.active = False
            self.fault_history.append({
                "action": "REMOVE",
                "sim_time": current_sim_time,
                "fault": asdict(fault)
            })

            # If physical fault was removed, restore simulator physical settings
            if simulator is not None and fault.category == FaultCategory.PHYSICAL:
                self._restore_physical_state(fault, simulator)
            return True
        return False

    def clear_all_faults(self, simulator: Optional[LiveIndustrialSimulator] = None, current_sim_time: float = 0.0) -> None:
        """Remove all active faults."""
        fault_ids = list(self.active_faults.keys())
        for fid in fault_ids:
            self.remove_fault(fid, simulator, current_sim_time)

    def _get_train_index(self, target: str) -> int:
        """Infer train index from target tag name (e.g. FIT_101 -> 0, FIT_201 -> 1)."""
        if "201" in target or "202" in target or target.endswith("_2") or "train_2" in target:
            return 1
        return 0

    def _restore_physical_state(self, fault: InjectedFault, simulator: LiveIndustrialSimulator) -> None:
        """Revert physical overrides on the simulator trains."""
        train_idx = self._get_train_index(fault.target)
        if 0 <= train_idx < len(simulator.trains):
            tr = simulator.trains[train_idx]
            if fault.fault_type == FaultType.PUMP_TRIP:
                tr.pump_mechanical_failed = False
            elif fault.fault_type == FaultType.VALVE_STUCK:
                tr.valve_mechanically_stuck = False
            elif fault.fault_type == FaultType.PIPE_LEAK:
                tr.pipe_leak_rate = 0.0

    def apply_physical_faults(self, simulator: LiveIndustrialSimulator) -> None:
        """Apply active physical faults into the simulator state before stepping."""
        cur_time = simulator.current_time_s
        expired = [fid for fid, f in self.active_faults.items() if f.is_expired(cur_time)]
        for fid in expired:
            self.remove_fault(fid, simulator, cur_time)

        for fault in self.active_faults.values():
            if fault.category != FaultCategory.PHYSICAL:
                continue

            train_idx = self._get_train_index(fault.target)
            if not (0 <= train_idx < len(simulator.trains)):
                continue

            tr = simulator.trains[train_idx]
            if fault.fault_type == FaultType.PUMP_TRIP:
                tr.pump_mechanical_failed = True
            elif fault.fault_type == FaultType.VALVE_STUCK:
                tr.valve_mechanically_stuck = True
                tr.stuck_valve_position = float(fault.params.get("stuck_position", 0.0))
            elif fault.fault_type == FaultType.PIPE_LEAK:
                tr.pipe_leak_rate = float(fault.params.get("leak_rate", 12.0))

    def corrupt_telemetry(
        self,
        telemetry: Dict[str, float],
        current_sim_time: float
    ) -> Dict[str, float]:
        """Apply observation-layer faults to corrupt sensor readings without altering physics."""
        corrupted = dict(telemetry)

        for fault in self.active_faults.values():
            if fault.category != FaultCategory.OBSERVATION:
                continue

            tag = fault.target
            if tag not in corrupted:
                continue

            original_val = corrupted[tag]

            if fault.fault_type == FaultType.SENSOR_STUCK:
                stuck_val = float(fault.params.get("value", original_val))
                corrupted[tag] = stuck_val

            elif fault.fault_type == FaultType.SENSOR_BIAS:
                bias = float(fault.params.get("bias", 5.0))
                corrupted[tag] = original_val + bias

            elif fault.fault_type == FaultType.SENSOR_DRIFT:
                drift_rate = float(fault.params.get("drift_rate", 0.1))  # units/sec
                elapsed = max(0.0, current_sim_time - fault.start_sim_time)
                corrupted[tag] = original_val + drift_rate * elapsed

            elif fault.fault_type == FaultType.SENSOR_SPIKE:
                spike_mag = float(fault.params.get("magnitude", 25.0))
                corrupted[tag] = original_val + spike_mag

            elif fault.fault_type == FaultType.FLOW_METER_SPOOFING:
                # Spoofs a legitimate nominal flow reading regardless of actual physical flow
                spoofed_val = float(fault.params.get("spoofed_flow", 23.5))
                corrupted[tag] = spoofed_val

        return corrupted

    def get_active_fault_list(self) -> List[Dict[str, Any]]:
        """Return list of summaries for all currently active faults."""
        return [asdict(f) for f in self.active_faults.values()]
