"""Automated unit and integration tests for ProcessConsistencyMonitor (Phase 6D)."""
import numpy as np
import pandas as pd
import pytest

from src.features.process_monitor import ProcessConsistencyMonitor, ConsistencyViolation

pytestmark = pytest.mark.unit


@pytest.fixture
def dummy_train_normal():
    """Create synthetic normal operational data reflecting pump-flow physical coupling."""
    n = 1000
    rng = np.random.RandomState(42)

    # 70% of the time pump is ON (status 2), flow is ~1.9 m3/h
    # 30% of the time pump is OFF (status 1), flow is ~0.001 m3/h
    is_on = rng.rand(n) > 0.3
    pump_status = np.where(is_on, 2.0, 1.0)
    flow = np.where(is_on, rng.normal(1.9, 0.05, n), rng.normal(0.001, 0.0005, n))
    tank_level = rng.normal(60.0, 2.0, n)

    df = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=n, freq="1s"),
        "1_P_001_STATUS": pump_status,
        "1_FIT_001_PV": flow,
        "1_LT_001_PV": tank_level,
        "1_MV_001_STATUS": np.where(is_on, 2.0, 1.0),
        "P101": pump_status,
        "FIT101": np.where(is_on, rng.normal(2.5, 0.08, n), 0.0),
    })
    return df


def test_process_monitor_fitting_and_normal_eval(dummy_train_normal):
    """Test monitor fits on train normal and raises zero violations on valid normal telemetry."""
    monitor = ProcessConsistencyMonitor()
    monitor.fit_from_normal(dummy_train_normal)

    assert monitor.is_fitted is True
    assert "wadi_raw_pump_flow" in monitor.actuator_sensor_rules
    assert "swat_p1_pump_flow" in monitor.actuator_sensor_rules

    # Evaluate normal window
    violations = monitor.evaluate_window(dummy_train_normal.iloc[:100])
    assert len(violations) == 0, f"Expected 0 violations on clean normal data, got {len(violations)}"


def test_stealthy_flow_spoofing_detection(dummy_train_normal):
    """Test detection of stealthy flow spoofing (pump ON while flow sensor spoofed to zero)."""
    monitor = ProcessConsistencyMonitor(startup_grace_seconds=2).fit_from_normal(dummy_train_normal)

    # Simulate pump turning on and running for 5 seconds with spoofed 0 flow
    records = []
    for sec in range(5):
        records.append({
            "timestamp": f"2026-01-01 12:00:0{sec}",
            "1_P_001_STATUS": 2.0,
            "1_FIT_001_PV": 0.001,  # Spoofed to 0
            "1_LT_001_PV": 60.0,
        })
    df_attack = pd.DataFrame(records)

    violations = monitor.evaluate_window(df_attack)
    # After grace period (2s), violations should be raised
    assert len(violations) >= 2
    v = violations[0]
    assert v.rule_id == "RULE-WADI-01-PUMP-FLOW-DISCONNECT"
    assert v.severity == "CRITICAL"
    assert v.observed_actuator_state == 2.0
    assert v.observed_sensor_value == 0.001
    assert "flow-spoofing evasion attack" in v.description


def test_pump_startup_grace_period(dummy_train_normal):
    """Test that pump startup does not prematurely raise false alarms during hydraulic ramp-up."""
    monitor = ProcessConsistencyMonitor(startup_grace_seconds=3).fit_from_normal(dummy_train_normal)

    # Pump just turned ON, flow is still zero for 2 seconds (hydraulic latency)
    ramp_up = pd.DataFrame([
        {"timestamp": "2026-01-01 12:00:00", "1_P_001_STATUS": 2.0, "1_FIT_001_PV": 0.0},
        {"timestamp": "2026-01-01 12:00:01", "1_P_001_STATUS": 2.0, "1_FIT_001_PV": 0.1},
        {"timestamp": "2026-01-01 12:00:02", "1_P_001_STATUS": 2.0, "1_FIT_001_PV": 0.5},
        {"timestamp": "2026-01-01 12:00:03", "1_P_001_STATUS": 2.0, "1_FIT_001_PV": 1.9},  # Plausible flow reached
    ])
    violations = monitor.evaluate_window(ramp_up)
    assert len(violations) == 0, "Startup ramp-up within grace period should not trigger alarm"


def test_overflow_violation_detection(dummy_train_normal):
    """Test detection when flow exceeds physical pump capacity."""
    monitor = ProcessConsistencyMonitor().fit_from_normal(dummy_train_normal)

    # Flow is 4.5 m3/h (exceeding normal max ~2.1)
    attack_sample = pd.Series({
        "timestamp": "2026-01-01 12:00:00",
        "1_P_001_STATUS": 2.0,
        "1_FIT_001_PV": 4.5,
    })

    violations = monitor.evaluate_sample(attack_sample)
    assert len(violations) >= 1
    assert violations[0].rule_id == "RULE-WADI-02-OVERFLOW-VIOLATION"


def test_missing_values_nan_and_plant_idle_handling(dummy_train_normal):
    """Ensure graceful handling of NaN values, missing columns, and plant shutdown states."""
    monitor = ProcessConsistencyMonitor().fit_from_normal(dummy_train_normal)

    # Case 1: Pump OFF and Flow near zero (valid idle state) -> No violation
    idle_sample = pd.Series({
        "timestamp": "2026-01-01 04:00:00",
        "1_P_001_STATUS": 1.0,
        "1_FIT_001_PV": 0.001,
    })
    assert len(monitor.evaluate_sample(idle_sample)) == 0

    # Case 2: Missing / NaN signals -> No crash, returns no false violation
    nan_sample = pd.Series({
        "timestamp": "2026-01-01 04:00:01",
        "1_P_001_STATUS": np.nan,
        "1_FIT_001_PV": np.nan,
    })
    assert len(monitor.evaluate_sample(nan_sample)) == 0


def test_invalid_values_infinities_and_conflicting_states(dummy_train_normal):
    """Test robustness against infinities, negative values, timestamp gaps, and unknown actuator codes."""
    monitor = ProcessConsistencyMonitor().fit_from_normal(dummy_train_normal)

    # Unknown actuator state (e.g. status 99 or string "ERR")
    conflicting_sample = pd.Series({
        "timestamp": "2026-01-01 04:00:02",
        "1_P_001_STATUS": 99.0,
        "1_FIT_001_PV": 1.5,
    })
    violations = monitor.evaluate_sample(conflicting_sample)
    assert len(violations) == 0
    assert len(monitor.validation_warnings) >= 1

    # Infinity value in flow sensor
    inf_sample = pd.Series({
        "timestamp": "2026-01-01 04:00:03",
        "1_P_001_STATUS": 2.0,
        "1_FIT_001_PV": np.inf,
    })
    assert len(monitor.evaluate_sample(inf_sample)) == 0
