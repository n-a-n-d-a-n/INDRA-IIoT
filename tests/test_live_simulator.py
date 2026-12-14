"""Unit tests for LiveIndustrialSimulator (Phase 8A).

Validates:
1. Normal operation and continuous state progression.
2. Mass balance and tank level conservation equations.
3. Actuator limits and clamping constraints.
4. Reset determinism with identical seeds.
5. Numerical stability under large and small dt values.
6. Safe non-negative physical bounds under extreme actuator commands.
"""
import pytest
import numpy as np

from src.simulation.live_simulator import LiveIndustrialSimulator

pytestmark = pytest.mark.unit


def test_initial_state_and_feature_schema():
    sim = LiveIndustrialSimulator(n_trains=2, seed=42)
    obs = sim.get_telemetry()
    assert len(obs) == 26
    for feat in LiveIndustrialSimulator.FEATURE_NAMES:
        assert feat in obs
        assert isinstance(obs[feat], float)
        assert not np.isnan(obs[feat])
        assert not np.isinf(obs[feat])


def test_step_progression():
    sim = LiveIndustrialSimulator(n_trains=2, seed=42)
    assert sim.current_time_s == 0.0
    assert sim.step_count == 0

    obs1 = sim.step(dt=1.0)
    assert sim.current_time_s == 1.0
    assert sim.step_count == 1
    assert len(obs1) == 26

    obs2 = sim.step(dt=2.5)
    assert sim.current_time_s == 3.5
    assert sim.step_count == 2


def test_reset_determinism():
    sim1 = LiveIndustrialSimulator(n_trains=2, seed=123, enable_noise=True)
    sim2 = LiveIndustrialSimulator(n_trains=2, seed=123, enable_noise=True)

    # Step both 20 times
    for _ in range(20):
        obs1 = sim1.step(dt=1.0)
        obs2 = sim2.step(dt=1.0)
        assert obs1 == obs2

    # Reset with same seed
    sim1.reset(seed=999)
    sim2.reset(seed=999)
    for _ in range(10):
        assert sim1.step(dt=1.0) == sim2.step(dt=1.0)


def test_mass_balance_and_tank_drain():
    """Verify that stopping inflow or increasing pump speed causes tank level to drop consistently."""
    sim = LiveIndustrialSimulator(n_trains=2, seed=42, enable_noise=False)
    initial_level = sim.trains[0].tank_level

    # Set pump speed to maximum (1.0) and valve wide open
    sim.set_pump_speed(1.0, train_idx=0)
    sim.set_valve_position(100.0, train_idx=0)

    # Step 15 seconds
    for _ in range(15):
        sim.step(dt=1.0)

    # Outflow at max pump speed exceeds equilibrium inflow -> tank level decreases
    final_level = sim.trains[0].tank_level
    assert final_level < initial_level
    assert final_level > 0.0  # Must not be negative


def test_pump_turn_off_and_tank_fill():
    """Verify that turning off the pump causes outflow to cease and level to recover toward setpoint."""
    sim = LiveIndustrialSimulator(n_trains=2, seed=42, enable_noise=False)
    sim.trains[0].tank_level = 30.0  # Start lower than setpoint 55.0

    # Turn pump off
    sim.toggle_pump(state=0, train_idx=0)
    assert sim.trains[0].pump_state == 0

    # Step 10 seconds
    for _ in range(10):
        sim.step(dt=1.0)

    # Pump speed should decay toward 0
    assert sim.trains[0].pump_speed < 0.1
    assert sim.trains[0].flow_1 < 5.0
    # Inflow should fill the tank toward setpoint
    assert sim.trains[0].tank_level > 30.0


def test_actuator_limits_clamping():
    """Verify setpoints are strictly bounded within [0, 1] and [0, 100]."""
    sim = LiveIndustrialSimulator(n_trains=2, seed=42)

    # Pump speed over/under
    sim.set_pump_speed(1.5, train_idx=0)
    assert sim.trains[0].pump_target_speed == 1.0

    sim.set_pump_speed(-0.5, train_idx=0)
    assert sim.trains[0].pump_target_speed == 0.0

    # Valve position over/under
    sim.set_valve_position(150.0, train_idx=0)
    assert sim.trains[0].valve_target_pos == 100.0

    sim.set_valve_position(-20.0, train_idx=0)
    assert sim.trains[0].valve_target_pos == 0.0


def test_valve_throttling_flow():
    """Closing the valve should throttle downstream flow (FIT_102) to zero."""
    sim = LiveIndustrialSimulator(n_trains=2, seed=42, enable_noise=False)
    sim.set_pump_speed(0.8, train_idx=0)
    # Step to allow pump to spin up
    for _ in range(10):
        sim.step(dt=1.0)

    assert sim.trains[0].flow_1 > 20.0

    # Now close valve completely
    sim.set_valve_position(0.0, train_idx=0)
    for _ in range(15):
        sim.step(dt=1.0)

    obs = sim.get_telemetry()
    assert obs["FIT_101"] > 20.0   # Pump discharge flow remains high
    assert obs["FIT_102"] == 0.0   # Downstream flow is throttled to 0


def test_numerical_stability():
    """Verify stability under varying dt values without exploding or creating NaNs."""
    sim = LiveIndustrialSimulator(n_trains=2, seed=42)

    # Very small dt
    for _ in range(100):
        obs = sim.step(dt=0.01)
        for v in obs.values():
            assert not np.isnan(v) and not np.isinf(v)

    # Moderate dt
    for _ in range(20):
        obs = sim.step(dt=5.0)
        for v in obs.values():
            assert not np.isnan(v) and not np.isinf(v)
            assert 0.0 <= obs["LIT_101"] <= 100.0
            assert 0.0 <= obs["LIT_201"] <= 100.0
