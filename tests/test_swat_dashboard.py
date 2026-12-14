"""Tests for SWaT Dashboard Integration, Explainability, and Replay Service.

Verifies:
1. Real SWaT score loading & schema integrity
2. Calibrated threshold application (0.4533)
3. Timestamp alignment between scores and attack telemetry
4. Sensor-score alignment
5. Evidence-based explanation generation
6. Attack scenario catalog loading
7. Replay window construction & latency markers
8. Incident lifecycle state transitions & report generation
9. Synthetic mode regression safety
"""
import os
import json
import pytest
import pandas as pd
import numpy as np

from src.dashboard.swat_service import SWaTDataService
from src.explainability.swat_explainer import SWaTExplainer
from src.explainability.incident import IncidentManager, Incident
from dashboard.app import load_data, load_evaluation_results


@pytest.fixture(scope="module")
def swat_service():
    return SWaTDataService()


@pytest.fixture(scope="module")
def swat_explainer():
    return SWaTExplainer()


@pytest.fixture
def incident_mgr(tmp_path):
    temp_json = str(tmp_path / "test_incidents.json")
    mgr = IncidentManager(storage_path=temp_json)
    return mgr


SWAT_DASHBOARD_ARTIFACTS = [
    "results/swat/scores.parquet",
    "results/swat/scenario_eval.csv",
    "data/processed/swat/attack.parquet",
]


@pytest.mark.swat
@pytest.mark.skipif(
    not os.path.exists("results/swat/scores.parquet"),
    reason="SWaT scores.parquet missing; run python scripts/train_swat.py.",
)
def test_real_swat_score_loading(swat_service):
    """Verify SWaT score artifact loads with exact row count and required columns."""
    scores = swat_service.load_scores()
    assert len(scores) == 449919, f"Expected 449,919 score rows, got {len(scores)}"
    expected_cols = [
        "timestamp", "is_anomaly", "score_if", "score_dbscan",
        "score_ae", "score_gmm", "score_ensemble"
    ]
    for c in expected_cols:
        assert c in scores.columns, f"Missing score column: {c}"
        assert not scores[c].isna().any(), f"Column {c} contains NaN values"


@pytest.mark.swat
@pytest.mark.skipif(
    not os.path.exists("results/swat/scores.parquet"),
    reason="SWaT scores.parquet missing; run python scripts/train_swat.py.",
)
def test_threshold_application(swat_service):
    """Verify calibrated ensemble threshold 0.4533 applies deterministically."""
    scores = swat_service.load_scores()
    threshold = 0.4533

    alerts = scores["score_ensemble"] >= threshold
    alert_count = alerts.sum()
    assert alert_count > 0, "Ensemble threshold triggered zero alerts."

    # Verify score bounds [0, 1]
    assert scores["score_ensemble"].min() >= 0.0
    assert scores["score_ensemble"].max() <= 1.0


@pytest.mark.swat
@pytest.mark.skipif(
    not (os.path.exists("results/swat/scores.parquet") and os.path.exists("data/processed/swat/attack.parquet")),
    reason="SWaT attack.parquet / scores.parquet missing; see data/README.md.",
)
def test_timestamp_alignment(swat_service):
    """Verify scores.parquet timestamps match SWaT attack parquet timestamps exactly."""
    scores = swat_service.load_scores()
    attack_head = swat_service.load_attack_window(
        pd.to_datetime("2015-12-28 10:00:00"),
        pd.to_datetime("2015-12-28 10:00:05")
    )
    assert not attack_head.empty
    assert attack_head["timestamp"].iloc[0] == scores["timestamp"].iloc[0]
    assert attack_head["timestamp"].iloc[0] == pd.Timestamp("2015-12-28 10:00:00")


@pytest.mark.swat
@pytest.mark.skipif(
    not (os.path.exists("results/swat/scores.parquet") and os.path.exists("data/processed/swat/attack.parquet")),
    reason="SWaT attack.parquet / scores.parquet missing; see data/README.md.",
)
def test_sensor_score_alignment(swat_service):
    """Verify physical sensor telemetry aligns with model scores by timestamp."""
    t_start = pd.to_datetime("2015-12-28 10:51:00")
    t_end = pd.to_datetime("2015-12-28 10:52:00")

    tel_slice = swat_service.load_attack_window(t_start, t_end, sensors=["LIT101", "FIT101"])
    scores = swat_service.load_scores()
    scores_slice = scores[(scores["timestamp"] >= t_start) & (scores["timestamp"] <= t_end)]

    assert len(tel_slice) == len(scores_slice)
    assert (tel_slice["timestamp"].values == scores_slice["timestamp"].values).all()


@pytest.mark.unit
def test_explanation_generation(swat_explainer):
    """Verify evidence-based explanation generation without causal claims."""
    dummy_sensors = {
        "FIT101": 2.65,
        "LIT101": 810.0,
        "MV101": 0.0,
        "DPIT301": 35.0,
    }
    dummy_scores = {
        "if": 1.0,
        "dbscan": 0.05,
        "ae": 1.0,
        "gmm": 0.0,
        "ensemble": 0.7625,
    }

    explanation = swat_explainer.explain(
        timestamp="2015-12-28 11:22:05",
        sensor_values=dummy_sensors,
        model_scores=dummy_scores,
        top_k=3,
    )

    assert explanation.is_alert is True
    assert explanation.severity in ["CRITICAL", "HIGH"]
    assert explanation.model_agreement_count == 3
    assert len(explanation.top_contributing_sensors) == 3
    # Check non-causal evidence wording
    assert "Sensor deviation associated with this anomaly" in explanation.summary_text
    assert "caused" not in explanation.summary_text.lower()


@pytest.mark.swat
@pytest.mark.skipif(
    not os.path.exists("results/swat/scenario_eval.csv"),
    reason="SWaT scenario_eval.csv missing; run python scripts/train_swat.py.",
)
def test_scenario_loading(swat_service):
    """Verify attack scenario catalog loads from scenario_eval.csv and metadata."""
    scenarios = swat_service.load_scenarios()
    assert not scenarios.empty
    assert len(scenarios) >= 30, f"Expected at least 30 scenarios, found {len(scenarios)}"
    assert "target" in scenarios.columns
    assert "detected_ensemble" in scenarios.columns
    assert "duration_s" in scenarios.columns


@pytest.mark.swat
@pytest.mark.skipif(
    not all(os.path.exists(p) for p in SWAT_DASHBOARD_ARTIFACTS),
    reason="SWaT replay artifacts (attack.parquet, scores.parquet, scenario_eval.csv) missing; see data/README.md.",
)
def test_replay_window_construction(swat_service):
    """Verify replay data returns pre/post buffers and detection latency markers."""
    replay = swat_service.get_replay_data(attack_id=2, pre_buffer_s=120, post_buffer_s=120)

    assert "df_telemetry" in replay
    assert "df_scores" in replay
    assert "t_onset" in replay
    assert "t_first_ensemble" in replay
    assert "detection_delay_s" in replay

    # Attack #2 is 442 seconds. Window = 120 + 442 + 120 = 682 +/- 5
    n_samples = len(replay["df_scores"])
    assert 670 <= n_samples <= 695
    assert replay["t_first_ensemble"] is not None
    assert replay["detection_delay_s"] > 0


@pytest.mark.unit
def test_incident_lifecycle(incident_mgr):
    """Verify incident state transitions: NEW -> ACKNOWLEDGED -> REVIEW -> RESOLVED."""
    inc = incident_mgr.create_incident(
        incident_id="INC-TEST-001",
        timestamp="2015-12-28 10:51:10",
        ensemble_score=0.812,
        threshold=0.4533,
        severity="HIGH",
        top_sensors=[{"sensor": "LIT101", "rel_deviation": 3.4}],
        model_scores={"ensemble": 0.812},
        model_votes={"if": 1, "dbscan": 1, "ae": 1, "gmm": 0},
        model_agreement="3/4 models",
    )
    assert inc.status == "NEW"

    # Acknowledge
    ok_ack = incident_mgr.acknowledge_incident("INC-TEST-001", operator_name="Operator Alice")
    assert ok_ack is True
    assert incident_mgr.incidents["INC-TEST-001"].status == "ACKNOWLEDGED"
    assert incident_mgr.incidents["INC-TEST-001"].acknowledged_by == "Operator Alice"

    # Add Note
    ok_note = incident_mgr.add_operator_note("INC-TEST-001", "Operator Alice", "Tank level rising unexpectedly.")
    assert ok_note is True
    assert len(incident_mgr.incidents["INC-TEST-001"].operator_notes) == 1

    # Move to Review
    ok_rev = incident_mgr.move_to_review("INC-TEST-001")
    assert ok_rev is True
    assert incident_mgr.incidents["INC-TEST-001"].status == "REVIEW"

    # Resolve
    ok_res = incident_mgr.resolve_incident("INC-TEST-001", resolution_notes="Pump de-energized, sensor checked.")
    assert ok_res is True
    assert incident_mgr.incidents["INC-TEST-001"].status == "RESOLVED"

    # Generate Markdown Report
    report = incident_mgr.generate_markdown_report("INC-TEST-001")
    assert "# 🏭 INDRA-IIoT SWaT Incident Investigation Report" in report
    assert "Operator Alice" in report
    assert "RESOLVED" in report


@pytest.mark.synthetic_data
@pytest.mark.skipif(
    not os.path.exists("data/raw/synthetic/synthetic_dataset.parquet"),
    reason="Generated synthetic dataset missing; run python -m src.data.generator.generate --config configs/default.yaml configs/synthetic.yaml --out data/raw/synthetic/.",
)
def test_synthetic_mode_regression():
    """Verify synthetic dataset loading and evaluation results remain intact."""
    df_synth, events = load_data()
    assert df_synth is not None, "Synthetic dataset failed to load."
    assert len(df_synth) > 0, "Synthetic dataset is empty."
    assert "is_anomaly" in df_synth.columns

    eval_results = load_evaluation_results()
    assert eval_results is None or isinstance(eval_results, dict), "Evaluation results should be None or dict."
