"""End-to-End Closed-Loop Integration Tests for Phase 8.

Verifies the complete pipeline:
Operator Action / Fault Injection
  -> Physics Process State Update
  -> New Sensor Observation Extraction
  -> Preprocessing & Online Model Inference
  -> Score & Calibrated Threshold Comparison
  -> Dynamic Alarm Update & Process Consistency Monitoring
  -> Fault Removal & Reset Recovery
"""
import pytest
import numpy as np

from src.simulation.live_simulator import LiveIndustrialSimulator
from src.simulation.faults import FaultInjector, FaultType
from src.simulation.online_detector import OnlineAnomalyDetector, OnlineDetectionResult

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def pipeline_setup():
    """Build connected simulator, fault injector, and fitted online detector."""
    sim = LiveIndustrialSimulator(n_trains=2, seed=42, enable_noise=True)
    injector = FaultInjector()
    detector = OnlineAnomalyDetector(history_buffer_size=100, random_state=42)
    detector.fit_baseline(n_baseline_samples=250)
    return sim, injector, detector


def test_1_normal_closed_loop_progression(pipeline_setup):
    """1. Normal operation advances process and produces new observations."""
    sim, injector, detector = pipeline_setup
    sim.reset(seed=42)
    injector.clear_all_faults(sim)

    results = []
    for _ in range(15):
        injector.apply_physical_faults(sim)
        raw_obs = sim.step(dt=1.0)
        corrupted_obs = injector.corrupt_telemetry(raw_obs, sim.current_time_s)
        res = detector.score_observation(corrupted_obs, sim_time=sim.current_time_s)
        results.append(res)

    assert sim.current_time_s == 15.0
    assert len(results) == 15
    # Normal operation should have low scores and zero consistency violations
    for r in results:
        assert len(r.consistency_violations) == 0


def test_2_physical_pump_failure_changes_process(pipeline_setup):
    """2. A physical pump failure changes the actual physical process behavior."""
    sim, injector, detector = pipeline_setup
    sim.reset(seed=42)
    injector.clear_all_faults(sim)

    # Advance normal
    for _ in range(5):
        sim.step(dt=1.0)
    assert sim.trains[0].flow_1 > 20.0

    # Inject physical pump trip
    fid = injector.inject_fault(
        fault_type=FaultType.PUMP_TRIP,
        target="train_1",
        current_sim_time=sim.current_time_s
    )

    # Step forward with physical fault
    for _ in range(15):
        injector.apply_physical_faults(sim)
        raw_obs = sim.step(dt=1.0)
        corrupted_obs = injector.corrupt_telemetry(raw_obs, sim.current_time_s)
        detector.score_observation(corrupted_obs, sim_time=sim.current_time_s)

    # Physical pump speed and discharge flow drop to 0
    assert sim.trains[0].pump_mechanical_failed is True
    assert sim.trains[0].flow_1 == 0.0

    # Clean up
    injector.remove_fault(fid, simulator=sim, current_sim_time=sim.current_time_s)


def test_3_sensor_spoofing_preserves_physical_truth(pipeline_setup):
    """3. Sensor spoofing changes observed telemetry without falsely altering physical state."""
    sim, injector, detector = pipeline_setup
    sim.reset(seed=42)
    injector.clear_all_faults(sim)

    # Command pump to max to cause tank to drain physically
    sim.set_pump_speed(1.0, train_idx=0)

    # Inject sensor spoofing: sensor reports LIT_101 is fixed at 55.0%
    fid = injector.inject_fault(
        fault_type=FaultType.SENSOR_STUCK,
        target="LIT_101",
        params={"value": 55.0},
        current_sim_time=sim.current_time_s
    )

    for _ in range(15):
        injector.apply_physical_faults(sim)
        raw_obs = sim.step(dt=1.0)
        corrupted_obs = injector.corrupt_telemetry(raw_obs, sim.current_time_s)
        detector.score_observation(corrupted_obs, sim_time=sim.current_time_s)

    # Observed sensor reports 55.0
    assert corrupted_obs["LIT_101"] == 55.0
    # True physical tank level drained significantly
    assert sim.trains[0].tank_level < 54.5
    assert sim.trains[0].tank_level != 55.0

    injector.remove_fault(fid, simulator=sim, current_sim_time=sim.current_time_s)


def test_4_and_5_fault_triggers_demonstrable_detection(pipeline_setup):
    """4 & 5. Online inference adapter receives observations and triggers demonstrable detection."""
    sim, injector, detector = pipeline_setup
    sim.reset(seed=42)
    injector.clear_all_faults(sim)

    # Step baseline
    for _ in range(5):
        sim.step(dt=1.0)

    # Inject sensor spike / extreme bias (+30.0 bar on PIT_101)
    fid_spike = injector.inject_fault(
        fault_type=FaultType.SENSOR_SPIKE,
        target="PIT_101",
        params={"magnitude": 30.0},
        current_sim_time=sim.current_time_s
    )

    injector.apply_physical_faults(sim)
    raw_obs = sim.step(dt=1.0)
    corrupted_obs = injector.corrupt_telemetry(raw_obs, sim.current_time_s)
    res_spike = detector.score_observation(corrupted_obs, sim_time=sim.current_time_s)

    # Demonstrable detection response
    assert res_spike.overall_alert is True
    assert res_spike.norm_scores["autoencoder"] > 0.95 or res_spike.norm_scores["gmm"] > 0.95
    assert any("PIT_101" in s[0] for s in res_spike.contributing_sensors)

    injector.remove_fault(fid_spike, simulator=sim, current_sim_time=sim.current_time_s)

    # Test Scenario B: Flow meter spoofing (WaDi Attack #2)
    # Turn pump 101 OFF
    sim.toggle_pump(state=0, train_idx=0)
    for _ in range(15):
        sim.step(dt=1.0)

    fid_spoof = injector.inject_fault(
        fault_type=FaultType.FLOW_METER_SPOOFING,
        target="FIT_101",
        params={"spoofed_flow": 24.5},
        current_sim_time=sim.current_time_s
    )

    injector.apply_physical_faults(sim)
    raw_obs = sim.step(dt=1.0)
    corrupted_obs = injector.corrupt_telemetry(raw_obs, sim.current_time_s)
    res_spoof = detector.score_observation(corrupted_obs, sim_time=sim.current_time_s)

    # ProcessConsistencyMonitor MUST catch this immediately!
    assert len(res_spoof.consistency_violations) > 0
    assert "RULE-PUMP-FLOW-DISCONNECT" in res_spoof.consistency_violations[0].rule_id
    assert res_spoof.overall_alert is True

    injector.remove_fault(fid_spoof, simulator=sim, current_sim_time=sim.current_time_s)


def test_6_clearing_fault_restores_nominal_behavior(pipeline_setup):
    """6. Clearing the fault changes subsequent behavior and returns scores to normal."""
    sim, injector, detector = pipeline_setup
    sim.reset(seed=42)
    injector.clear_all_faults(sim)

    # Turn pump on and step normally
    sim.toggle_pump(state=1, train_idx=0)
    sim.set_pump_speed(0.55, train_idx=0)
    for _ in range(10):
        sim.step(dt=1.0)

    # Inject and then clear fault
    fid = injector.inject_fault(
        fault_type=FaultType.SENSOR_BIAS,
        target="FIT_101",
        params={"bias": 25.0},
        current_sim_time=sim.current_time_s
    )
    raw = sim.step(dt=1.0)
    corrupted = injector.corrupt_telemetry(raw, sim.current_time_s)
    res_bad = detector.score_observation(corrupted, sim_time=sim.current_time_s)
    assert res_bad.overall_alert is True

    # Clear fault
    injector.remove_fault(fid, simulator=sim, current_sim_time=sim.current_time_s)

    # Step clean for 5 seconds
    res_recovered = None
    for _ in range(5):
        raw = sim.step(dt=1.0)
        clean = injector.corrupt_telemetry(raw, sim.current_time_s)
        res_recovered = detector.score_observation(clean, sim_time=sim.current_time_s)

    # Alert should clear
    assert res_recovered.overall_alert is False
    assert len(res_recovered.consistency_violations) == 0


def test_7_reset_restores_initial_state(pipeline_setup):
    """7. Reset restores fresh initial state and clears history/alerts."""
    sim, injector, detector = pipeline_setup

    # Mutate everything
    sim.set_pump_speed(0.1, train_idx=0)
    sim.trains[0].tank_level = 90.0
    injector.inject_fault(FaultType.PUMP_TRIP, target="train_1", current_sim_time=50.0)

    # Reset
    sim.reset(seed=42)
    injector.clear_all_faults(sim)
    detector.history_buffer.clear()

    assert sim.current_time_s == 0.0
    assert sim.step_count == 0
    assert len(injector.active_faults) == 0
    assert sim.trains[0].tank_level == 55.0
    assert sim.trains[0].pump_speed == 0.55
    assert not sim.trains[0].pump_mechanical_failed
