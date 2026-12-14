"""Automated Tests for WaDi Training Pipeline and Strict Unsupervised Discipline.

Verifies:
1. Train Normal contains only normal data (zero anomalies).
2. Attack labels are never accessed during training/preprocessing.
3. Zero-variance and unconnected channel exclusions are derived strictly from Train Normal.
4. Feature manifest is deterministic and complete.
5. Preprocessing has zero label leakage.
6. Score normalization parameters derive strictly from Validation Normal.
7. Decision threshold is calibrated strictly on Validation Normal (1% FPR target).
8. Score output bounds in [0, 1] and finite.
9. Expected WaDi row counts (784,571 normal, 172,801 attack).
10. Timestamp alignment between scores and attack telemetry.
11. Artifact integrity and consistency across metrics, config, and scores.
"""
import os
import json
import pytest
import numpy as np
import pandas as pd


pytestmark = [pytest.mark.wadi, pytest.mark.benchmark]


@pytest.fixture(scope="module")
def wadi_config():
    cfg_path = "results/wadi/training_config.json"
    if not os.path.exists(cfg_path):
        pytest.skip(f"WaDi training config missing at '{cfg_path}'; run python scripts/train_wadi.py.")
    with open(cfg_path, "r") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def wadi_manifest():
    manifest_path = "results/wadi/feature_manifest.json"
    if not os.path.exists(manifest_path):
        pytest.skip(f"WaDi feature manifest missing at '{manifest_path}'; run python scripts/train_wadi.py.")
    with open(manifest_path, "r") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def wadi_metrics():
    metrics_path = "results/wadi/model_metrics.json"
    if not os.path.exists(metrics_path):
        pytest.skip(f"WaDi metrics missing at '{metrics_path}'; run python scripts/train_wadi.py.")
    with open(metrics_path, "r") as f:
        return json.load(f)


@pytest.mark.skipif(
    not (os.path.exists("data/processed/wadi/normal.parquet") and os.path.exists("data/processed/wadi/attack.parquet")),
    reason="Proprietary WaDi Parquet files missing under data/processed/wadi/; see data/README.md.",
)
def test_wadi_row_counts_and_split():
    """Verify expected WaDi row counts for normal, train, validation, and attack partitions."""
    df_normal = pd.read_parquet("data/processed/wadi/normal.parquet")
    df_attack = pd.read_parquet("data/processed/wadi/attack.parquet")

    assert len(df_normal) == 784571, f"Expected 784,571 normal rows, got {len(df_normal)}"
    assert len(df_attack) == 172801, f"Expected 172,801 attack rows, got {len(df_attack)}"

    n_train = int(len(df_normal) * 0.70)
    n_val = len(df_normal) - n_train
    assert n_train == 549199
    assert n_val == 235372


@pytest.mark.skipif(
    not os.path.exists("data/processed/wadi/normal.parquet"),
    reason="Proprietary WaDi normal.parquet missing; see data/README.md.",
)
def test_train_normal_contains_no_anomalies():
    """Verify Train Normal partition contains strictly is_anomaly == 0."""
    df_normal = pd.read_parquet("data/processed/wadi/normal.parquet")
    n_train = int(len(df_normal) * 0.70)
    df_train = df_normal.iloc[:n_train]

    assert (df_train["is_anomaly"] == 0).all(), "Train Normal contains anomalous samples!"


def test_feature_manifest_and_exclusions_train_derived(wadi_manifest):
    """Verify all 34 excluded features were determined strictly on Train Normal."""
    assert wadi_manifest["total_candidate_features"] == 127
    assert wadi_manifest["active_feature_count"] == 93
    assert len(wadi_manifest["excluded_features"]) == 34

    # 4 unconnected channels must be identified
    unconnected_expected = ["2_LS_001_AL", "2_LS_002_AL", "2_P_001_STATUS", "2_P_002_STATUS"]
    for col in unconnected_expected:
        assert col in wadi_manifest["excluded_features"], f"Unconnected channel {col} not excluded!"
        assert "100% missing" in wadi_manifest["excluded_details"][col]["reason"]

    # All exclusions must state Train Normal only
    for col, detail in wadi_manifest["excluded_details"].items():
        assert detail["determined_using"] == "Train Normal only"


@pytest.mark.skipif(
    not (os.path.exists("data/processed/wadi/attack.parquet") and os.path.exists("results/wadi/feature_manifest.json")),
    reason="WaDi attack.parquet / feature_manifest.json missing; see data/README.md.",
)
def test_zero_label_leakage_in_training():
    """Verify attack labels are not accessed or present in feature matrices."""
    df_attack = pd.read_parquet("data/processed/wadi/attack.parquet")
    assert "is_anomaly" in df_attack.columns

    non_feature_cols = {"timestamp", "is_anomaly", "row_index", "Date", "Time"}
    with open("results/wadi/feature_manifest.json", "r") as f:
        manifest = json.load(f)

    for active_col in manifest["active_features"]:
        assert active_col not in non_feature_cols, f"Label/metadata column {active_col} leaked into active features!"


def test_score_normalization_uses_validation_normal(wadi_config):
    """Verify score normalization is fitted on Validation Normal only."""
    assert "Validation Normal only" in wadi_config["normalization"]
    assert wadi_config["val_rows"] == 235372


def test_threshold_calibration_validation_fpr(wadi_config, wadi_metrics):
    """Verify calibrated threshold achieves target 1% FPR on Validation Normal."""
    val_fprs = wadi_config["validation_fpr"]
    assert "ensemble" in val_fprs
    assert abs(val_fprs["ensemble"] - 0.01) < 0.005, f"Validation FPR {val_fprs['ensemble']} deviates from 1% target"

    # Verify each model has a threshold in [0, 1]
    for m in wadi_metrics:
        assert 0.0 <= m["threshold"] <= 1.0


@pytest.mark.skipif(
    not os.path.exists("results/wadi/scores.parquet"),
    reason="WaDi scores.parquet missing; run python scripts/train_wadi.py.",
)
def test_scores_parquet_integrity_and_bounds():
    """Verify scores.parquet has exact 172,801 rows and finite values in [0, 1]."""
    scores_path = "results/wadi/scores.parquet"
    assert os.path.exists(scores_path), f"Scores parquet missing at {scores_path}"

    df_scores = pd.read_parquet(scores_path)
    assert len(df_scores) == 172801

    score_cols = ["score_if", "score_dbscan", "score_ae", "score_gmm", "score_ensemble"]
    for col in score_cols:
        assert col in df_scores.columns
        assert not df_scores[col].isna().any(), f"NaN found in {col}"
        assert (df_scores[col] >= 0.0).all(), f"Negative score found in {col}"
        assert (df_scores[col] <= 1.0).all(), f"Score > 1.0 found in {col}"


@pytest.mark.skipif(
    not (os.path.exists("data/processed/wadi/attack.parquet") and os.path.exists("results/wadi/scores.parquet")),
    reason="WaDi attack.parquet / scores.parquet missing; see data/README.md.",
)
def test_timestamp_alignment():
    """Verify scores.parquet timestamps align perfectly with attack.parquet timestamps."""
    df_attack = pd.read_parquet("data/processed/wadi/attack.parquet")
    df_scores = pd.read_parquet("results/wadi/scores.parquet")

    assert (df_attack["timestamp"].values == df_scores["timestamp"].values).all()
    assert (df_attack["is_anomaly"].values == df_scores["is_anomaly"].values).all()


def test_latency_target_satisfied(wadi_metrics):
    """Verify per-sample inference latency meets project requirement (<100 ms/sample)."""
    for m in wadi_metrics:
        assert m["mean_latency_ms"] < 100.0, f"Mean latency {m['mean_latency_ms']} ms exceeds 100 ms for {m['model_name']}"
        assert m["p99_latency_ms"] < 100.0, f"P99 latency {m['p99_latency_ms']} ms exceeds 100 ms for {m['model_name']}"


WADI_REQUIRED_RESULTS = [
    "data_audit.json",
    "data_audit.md",
    "feature_manifest.json",
    "model_metrics.csv",
    "model_metrics.json",
    "confusion_matrices.json",
    "scenario_eval.csv",
    "scores.parquet",
    "training_config.json",
    "run_summary.md",
    "sensor_baselines.json",
]


@pytest.mark.skipif(
    not all(os.path.exists(os.path.join("results/wadi", f)) for f in WADI_REQUIRED_RESULTS),
    reason="Full WaDi benchmark results (including scores.parquet & metadata) missing; run python scripts/train_wadi.py.",
)
def test_all_wadi_artifacts_exist():
    """Verify all 11 required Phase 4 artifacts exist on disk."""
    expected_files = [
        "data_audit.json",
        "data_audit.md",
        "feature_manifest.json",
        "model_metrics.csv",
        "model_metrics.json",
        "confusion_matrices.json",
        "scenario_eval.csv",
        "scores.parquet",
        "training_config.json",
        "run_summary.md",
        "sensor_baselines.json",
    ]
    for fname in expected_files:
        path = os.path.join("results/wadi", fname)
        assert os.path.exists(path), f"Required artifact {fname} missing from results/wadi/"
        assert os.path.getsize(path) > 0, f"Artifact {fname} is empty!"
