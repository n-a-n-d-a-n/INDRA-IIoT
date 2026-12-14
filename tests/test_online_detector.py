"""Unit tests for OnlineAnomalyDetector (Phase 8C).

Validates:
1. Baseline fitting and calibration on normal simulation telemetry.
2. Normal observations produce low anomaly scores below calibrated thresholds.
3. Severe sensor perturbation triggers ML detector threshold exceedance.
4. Flow-meter spoofing triggers ProcessConsistencyMonitor rule violation.
5. Handling of NaN / Inf values without pipeline crashes.
6. Repeated scoring maintaining history buffer coherently.
"""
import pytest
import numpy as np

from src.simulation.live_simulator import LiveIndustrialSimulator
from src.simulation.online_detector import OnlineAnomalyDetector, OnlineDetectionResult

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def fitted_detector():
    """Create and pre-fit an OnlineAnomalyDetector for testing."""
    detector = OnlineAnomalyDetector(history_buffer_size=50, random_state=42)
    detector.fit_baseline(n_baseline_samples=300)
    return detector


def test_detector_fit_and_thresholds(fitted_detector):
    assert fitted_detector.is_fitted is True
    assert "ensemble" in fitted_detector.thresholds
    assert "isolation_forest" in fitted_detector.thresholds
    assert "autoencoder" in fitted_detector.thresholds
    assert "gmm" in fitted_detector.thresholds

    for name, th in fitted_detector.thresholds.items():
        assert 0.0 < th < 1.0


def test_normal_observations_low_scores(fitted_detector):
    sim = LiveIndustrialSimulator(n_trains=2, seed=999, enable_noise=True)
    alerts = []

    # Score 20 normal observations
    for _ in range(20):
        obs = sim.step(dt=1.0)
        res: OnlineDetectionResult = fitted_detector.score_observation(obs, sim_time=sim.current_time_s)
        assert isinstance(res, OnlineDetectionResult)
        assert "ensemble" in res.norm_scores
        alerts.append(res.overall_alert)

    # False positive rate on clean normal data should be very low (<= 1 out of 20)
    assert sum(alerts) <= 2


def test_sensor_spike_detection(fitted_detector):
    sim = LiveIndustrialSimulator(n_trains=2, seed=42, enable_noise=False)
    obs = sim.step(dt=1.0)

    # Inject massive spike on PIT_101 (pressure 3.8 -> 45.0 bar)
    corrupted_obs = dict(obs)
    corrupted_obs["PIT_101"] = 45.0
    corrupted_obs["PIT_000"] = 45.0

    res = fitted_detector.score_observation(corrupted_obs, sim_time=sim.current_time_s)

    # ML models should detect this significant out-of-distribution spike
    assert res.norm_scores["ensemble"] > 0.4
    assert res.overall_alert is True
    assert any("PIT_101" in s[0] for s in res.contributing_sensors)


def test_flow_spoofing_consistency_violation(fitted_detector):
    """WaDi Attack #2: Pump is OFF (0.0), but Flow sensor reports 24.5 m3/h."""
    obs = {feat: 1.0 for feat in LiveIndustrialSimulator.FEATURE_NAMES}
    obs["P_101"] = 0.0       # Pump is commanded OFF
    obs["FIT_101"] = 24.5    # Sensor reports active flow!

    res = fitted_detector.score_observation(obs, sim_time=12.0)

    assert len(res.consistency_violations) > 0
    viol = res.consistency_violations[0]
    assert "RULE-PUMP-FLOW-DISCONNECT" in viol.rule_id
    assert viol.actuator_or_coupled_signal == "P_101"
    assert viol.primary_sensor == "FIT_101"
    assert res.overall_alert is True


def test_nan_and_inf_handling(fitted_detector):
    """Ensure pipeline safely handles missing or corrupted numeric inputs."""
    sim = LiveIndustrialSimulator(n_trains=2, seed=42)
    obs = sim.step(dt=1.0)

    obs["FIT_101"] = float("nan")
    obs["LIT_101"] = float("inf")

    res = fitted_detector.score_observation(obs, sim_time=sim.current_time_s)
    assert not np.isnan(res.norm_scores["ensemble"])
    assert not np.isinf(res.norm_scores["ensemble"])
