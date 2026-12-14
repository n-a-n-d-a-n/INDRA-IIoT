"""Tests for WaDi Dashboard Integration, Explainability, and Replay Service.

Verifies:
1. Real WaDi score loading & schema integrity
2. Calibrated threshold application (0.942921)
3. Timestamp alignment between scores and attack telemetry
4. Sensor-score alignment
5. Evidence-based explanation generation & stage attribution
6. Attack scenario catalog loading (14 attacks)
7. Replay window construction & latency markers
8. Incident lifecycle state transitions & report generation
"""
import os
import json
import pytest
import pandas as pd
import numpy as np

from src.dashboard.wadi_service import WADIDataService
from src.explainability.wadi_explainer import WADIExplainer
from src.explainability.incident import IncidentManager, Incident


@pytest.fixture(scope="module")
def wadi_service():
    return WADIDataService()


@pytest.fixture(scope="module")
def wadi_explainer():
    return WADIExplainer()


@pytest.fixture
def wadi_incident_mgr(tmp_path):
    temp_json = str(tmp_path / "test_wadi_incidents.json")
    mgr = IncidentManager(storage_path=temp_json)
    return mgr


WADI_DASHBOARD_ARTIFACTS = [
    "results/wadi/scores.parquet",
    "results/wadi/scenario_eval.csv",
    "data/processed/wadi/attack.parquet",
]


@pytest.mark.wadi
@pytest.mark.skipif(
    not os.path.exists("results/wadi/scores.parquet"),
    reason="WaDi scores.parquet missing; run python scripts/train_wadi.py.",
)
def test_real_wadi_score_loading(wadi_service):
    """Verify WaDi score artifact loads with exact row count and required columns."""
    scores = wadi_service.load_scores()
    assert len(scores) == 172801, f"Expected 172,801 score rows, got {len(scores)}"
    expected_cols = [
        "timestamp", "is_anomaly", "score_if", "score_dbscan",
        "score_ae", "score_gmm", "score_ensemble"
    ]
    for c in expected_cols:
        assert c in scores.columns, f"Missing score column: {c}"
        assert not scores[c].isna().any(), f"Column {c} contains NaN values"


@pytest.mark.wadi
@pytest.mark.skipif(
    not os.path.exists("results/wadi/scores.parquet"),
    reason="WaDi scores.parquet missing; run python scripts/train_wadi.py.",
)
def test_wadi_threshold_application(wadi_service):
    """Verify calibrated ensemble threshold 0.9429 applies deterministically."""
    scores = wadi_service.load_scores()
    threshold = 0.942921

    alerts = scores["score_ensemble"] >= threshold
    alert_count = alerts.sum()
    assert alert_count > 0, "Ensemble threshold triggered zero alerts."

    # Verify score bounds [0, 1]
    assert scores["score_ensemble"].min() >= 0.0
    assert scores["score_ensemble"].max() <= 1.0


@pytest.mark.wadi
@pytest.mark.skipif(
    not (os.path.exists("results/wadi/scores.parquet") and os.path.exists("data/processed/wadi/attack.parquet")),
    reason="WaDi attack.parquet / scores.parquet missing; see data/README.md.",
)
def test_wadi_timestamp_alignment(wadi_service):
    """Verify scores.parquet timestamps match WaDi attack parquet timestamps exactly."""
    scores = wadi_service.load_scores()
    attack_head = wadi_service.load_attack_window(
        pd.to_datetime("2017-10-09 18:00:00"),
        pd.to_datetime("2017-10-09 18:00:05")
    )
    assert not attack_head.empty
    assert attack_head["timestamp"].iloc[0] == scores["timestamp"].iloc[0]
    assert attack_head["timestamp"].iloc[0] == pd.Timestamp("2017-10-09 18:00:00")


@pytest.mark.wadi
@pytest.mark.skipif(
    not (os.path.exists("results/wadi/scores.parquet") and os.path.exists("data/processed/wadi/attack.parquet")),
    reason="WaDi attack.parquet / scores.parquet missing; see data/README.md.",
)
def test_wadi_sensor_score_alignment(wadi_service):
    """Verify physical sensor telemetry aligns with model scores by timestamp."""
    t_start = pd.to_datetime("2017-10-10 11:30:40")
    t_end = pd.to_datetime("2017-10-10 11:31:40")

    tel_slice = wadi_service.load_attack_window(t_start, t_end, sensors=["2_MCV_101_CO", "TOTAL_CONS_REQUIRED_FLOW"])
    scores = wadi_service.load_scores()
    scores_slice = scores[(scores["timestamp"] >= t_start) & (scores["timestamp"] <= t_end)]

    assert len(tel_slice) == len(scores_slice)
    assert (tel_slice["timestamp"].values == scores_slice["timestamp"].values).all()


@pytest.mark.wadi
@pytest.mark.skipif(
    not os.path.exists("results/wadi/sensor_baselines.json"),
    reason="WaDi sensor_baselines.json missing; run python scripts/train_wadi.py.",
)
def test_wadi_explanation_generation(wadi_explainer):
    """Verify evidence-based explanation generation without causal claims."""
    dummy_sensors = {
        "2_MCV_101_CO": 0.0,
        "TOTAL_CONS_REQUIRED_FLOW": 0.02,
        "1_AIT_001_PV": 8.5,
        "2_LT_002_PV": 30.0,
    }
    dummy_scores = {
        "if": 1.0,
        "dbscan": 1.0,
        "ae": 1.0,
        "gmm": 1.0,
    }

    exp = wadi_explainer.explain_sample(
        timestamp="2017-10-10 11:30:45",
        ensemble_score=0.9820,
        model_scores=dummy_scores,
        sensor_readings=dummy_sensors,
        top_k=4,
    )

    assert exp.is_alert is True
    assert exp.severity == "CRITICAL"
    assert exp.model_agreement_count == 4
    assert len(exp.top_contributing_sensors) > 0
    assert "associated with" in exp.summary_text or "discrepancies" in exp.summary_text.lower() or "deviat" in exp.summary_text.lower()
    # Check non-causal discipline
    assert "caused" not in exp.summary_text.lower()

    # Check stage attribution
    for s in exp.top_contributing_sensors:
        assert s.description != ""
        assert s.rel_deviation >= 0.0


@pytest.mark.wadi
@pytest.mark.skipif(
    not os.path.exists("results/wadi/scenario_eval.csv"),
    reason="WaDi scenario_eval.csv missing; run python scripts/train_wadi.py.",
)
def test_wadi_scenario_loading(wadi_service):
    """Verify all 14 WaDi attack scenarios load with cataloged ground truth."""
    scenarios = wadi_service.load_scenarios()
    assert len(scenarios) == 14, f"Expected 14 scenarios, got {len(scenarios)}"
    expected_cols = ["attack_id", "target", "start", "end", "duration_s", "detected_ensemble"]
    for c in expected_cols:
        assert c in scenarios.columns, f"Missing scenario column: {c}"


@pytest.mark.wadi
@pytest.mark.skipif(
    not all(os.path.exists(p) for p in WADI_DASHBOARD_ARTIFACTS),
    reason="WaDi replay artifacts (attack.parquet, scores.parquet, scenario_eval.csv) missing; see data/README.md.",
)
def test_wadi_replay_window_construction(wadi_service):
    """Verify replay window constructs ±300s buffer with correct detection timestamps."""
    replay = wadi_service.get_replay_data(attack_id=5, pre_buffer_s=300, post_buffer_s=300)

    assert replay["scenario"]["attack_id"] == 5
    assert replay["t_onset"] == pd.Timestamp("2017-10-10 11:30:40")
    assert replay["t_window_start"] == pd.Timestamp("2017-10-10 11:25:40")
    assert replay["t_window_end"] == pd.Timestamp("2017-10-10 11:49:50")

    # Verify telemetry & scores are aligned within replay window
    assert len(replay["df_telemetry"]) > 0
    assert len(replay["df_scores"]) > 0
    assert replay["detection_delay_s"] == 6.0


@pytest.mark.unit
def test_wadi_incident_lifecycle(wadi_incident_mgr):
    """Verify WaDi incident creation, workflow transitions, and Markdown report generation."""
    # Seed default WaDi incidents
    wadi_incident_mgr.seed_default_wadi_incidents()
    assert len(wadi_incident_mgr.incidents) == 4
    assert "INC-WADI-005" in wadi_incident_mgr.incidents

    inc = wadi_incident_mgr.incidents["INC-WADI-005"]
    assert inc.status == "REVIEW"

    # Operator resolves incident
    ok = wadi_incident_mgr.resolve_incident("INC-WADI-005", "Customer valve supply re-established via bypass.")
    assert ok is True
    assert wadi_incident_mgr.incidents["INC-WADI-005"].status == "RESOLVED"

    # Generate Markdown report
    report = wadi_incident_mgr.generate_markdown_report("INC-WADI-005")
    assert "Incident Investigation Report" in report
    assert "INC-WADI-005" in report
    assert "2_MCV_101-601" in report
    assert "Customer valve supply re-established" in report
