"""Unit tests for interactive fault injection (Phase 8B).

Validates:
1. Physical pump trip causes physical speed and flow to drop to 0.
2. Observation sensor stuck freezes reported telemetry without altering physical level.
3. Observation sensor bias and drift corrupt telemetry without corrupting physical state.
4. Flow meter spoofing mimics WaDi Attack #2 (sensor reports nominal flow while pump is stopped).
5. Removing a fault restores normal operation cleanly.
6. Fault duration expiration automatically removes the fault.
"""
import pytest
from src.simulation.live_simulator import LiveIndustrialSimulator
from src.simulation.faults import FaultInjector, FaultType, FaultCategory

pytestmark = pytest.mark.unit


def test_physical_pump_trip():
    sim = LiveIndustrialSimulator(n_trains=2, seed=42, enable_noise=False)
    injector = FaultInjector()

    # Step normally
    for _ in range(5):
        sim.step(dt=1.0)
    assert sim.trains[0].flow_1 > 20.0
    assert not sim.trains[0].pump_mechanical_failed

    # Inject physical pump trip
    fid = injector.inject_fault(
        fault_type=FaultType.PUMP_TRIP,
        target="train_1",
        current_sim_time=sim.current_time_s
    )
    assert len(injector.active_faults) == 1

    # Step simulator with physical fault applied
    for _ in range(15):
        injector.apply_physical_faults(sim)
        sim.step(dt=1.0)

    # Physical pump speed and discharge flow drop to 0
    assert sim.trains[0].pump_mechanical_failed is True
    assert sim.trains[0].pump_speed == 0.0
    assert sim.trains[0].flow_1 == 0.0

    # Remove fault and verify physical recovery
    injector.remove_fault(fid, simulator=sim, current_sim_time=sim.current_time_s)
    assert sim.trains[0].pump_mechanical_failed is False

    for _ in range(15):
        injector.apply_physical_faults(sim)
        sim.step(dt=1.0)

    assert sim.trains[0].pump_speed > 0.5
    assert sim.trains[0].flow_1 > 20.0


def test_observation_sensor_stuck_vs_physical_truth():
    sim = LiveIndustrialSimulator(n_trains=2, seed=42, enable_noise=False)
    injector = FaultInjector()

    # Normal step
    for _ in range(5):
        sim.step(dt=1.0)

    # Force tank to drain by maxing pump speed
    sim.set_pump_speed(1.0, train_idx=0)

    # Inject sensor stuck on LIT_101 at 55.0%
    fid = injector.inject_fault(
        fault_type=FaultType.SENSOR_STUCK,
        target="LIT_101",
        params={"value": 55.0},
        current_sim_time=sim.current_time_s
    )

    # Step for 10 seconds
    for _ in range(10):
        injector.apply_physical_faults(sim)
        sim.step(dt=1.0)
        raw_telemetry = sim.get_telemetry()
        corrupted_telemetry = injector.corrupt_telemetry(raw_telemetry, sim.current_time_s)

        # Telemetry reports stuck at 55.0
        assert corrupted_telemetry["LIT_101"] == 55.0

    # BUT physical ground truth tank level has drained!
    physical_level = sim.trains[0].tank_level
    assert physical_level < 55.0
    assert physical_level != 55.0


def test_sensor_bias_and_drift():
    sim = LiveIndustrialSimulator(n_trains=2, seed=42, enable_noise=False)
    injector = FaultInjector()

    sim.step(dt=1.0)
    base_flow = sim.get_telemetry()["FIT_101"]

    # Add bias +10.0
    fid_bias = injector.inject_fault(
        fault_type=FaultType.SENSOR_BIAS,
        target="FIT_101",
        params={"bias": 10.0},
        current_sim_time=sim.current_time_s
    )
    raw = sim.get_telemetry()
    corrupted = injector.corrupt_telemetry(raw, sim.current_time_s)
    assert abs(corrupted["FIT_101"] - (raw["FIT_101"] + 10.0)) < 1e-4

    injector.remove_fault(fid_bias)

    # Add drift 1.0 unit / second
    fid_drift = injector.inject_fault(
        fault_type=FaultType.SENSOR_DRIFT,
        target="PIT_101",
        params={"drift_rate": 2.0},
        current_sim_time=sim.current_time_s
    )

    sim.step(dt=5.0)
    raw = sim.get_telemetry()
    corrupted = injector.corrupt_telemetry(raw, sim.current_time_s)
    # Elapsed is 5.0 seconds -> offset +10.0
    assert abs(corrupted["PIT_101"] - (raw["PIT_101"] + 10.0)) < 1e-4


def test_flow_meter_spoofing():
    """Mimic WaDi Attack #2: Pump is OFF, physical flow is 0, but sensor reports 24.5 m3/h."""
    sim = LiveIndustrialSimulator(n_trains=2, seed=42, enable_noise=False)
    injector = FaultInjector()

    # Turn off pump 101
    sim.toggle_pump(state=0, train_idx=0)
    for _ in range(15):
        sim.step(dt=1.0)

    assert sim.trains[0].pump_state == 0
    assert sim.trains[0].flow_1 == 0.0

    # Inject flow spoofing: sensor reports 24.5 m3/h
    injector.inject_fault(
        fault_type=FaultType.FLOW_METER_SPOOFING,
        target="FIT_101",
        params={"spoofed_flow": 24.5},
        current_sim_time=sim.current_time_s
    )

    raw = sim.get_telemetry()
    corrupted = injector.corrupt_telemetry(raw, sim.current_time_s)

    assert corrupted["P_101"] == 0.0          # Pump is OFF
    assert corrupted["FIT_101"] == 24.5       # SENSOR IS SPOOFED!
    assert sim.trains[0].flow_1 < 1.0         # True physical flow is 0.0


def test_fault_duration_expiration():
    sim = LiveIndustrialSimulator(n_trains=2, seed=42)
    injector = FaultInjector()

    # Add fault with duration 5.0s
    injector.inject_fault(
        fault_type=FaultType.PUMP_TRIP,
        target="train_1",
        duration_s=5.0,
        current_sim_time=0.0
    )
    assert len(injector.active_faults) == 1

    # Step 3s (not expired)
    sim.current_time_s = 3.0
    injector.apply_physical_faults(sim)
    assert len(injector.active_faults) == 1

    # Step to 6s (expired)
    sim.current_time_s = 6.0
    injector.apply_physical_faults(sim)
    assert len(injector.active_faults) == 0
