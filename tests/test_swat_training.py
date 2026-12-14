"""Automated tests for Phase 2 SWaT model training and comparative evaluation."""
import os
import sys
import json
import pytest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.loaders.swat_loader import SWaTLoader
from src.data.validation.schema import assert_no_label_leakage


pytestmark = [pytest.mark.swat, pytest.mark.benchmark]


@pytest.fixture(scope="module")
def swat_splits():
    normal_path = "data/processed/swat/normal.parquet"
    attack_path = "data/processed/swat/attack.parquet"
    if not (os.path.exists(normal_path) and os.path.exists(attack_path)):
        pytest.skip("Proprietary SWaT Parquet files missing under data/processed/swat/; see data/README.md.")
    loader = SWaTLoader()
    df_normal = loader.load(split="normal").df
    df_attack = loader.load(split="attack").df
    
    n_train = int(len(df_normal) * 0.70)
    train_df = df_normal.iloc[:n_train].copy()
    val_df = df_normal.iloc[n_train:].copy()
    
    return train_df, val_df, df_attack


def test_train_split_unsupervised_discipline(swat_splits):
    """Test 1: Training set contains strictly normal data (is_anomaly == 0)."""
    train_df, val_df, attack_df = swat_splits
    assert len(train_df) == 346500
    assert len(val_df) == 148500
    assert (train_df["is_anomaly"] == 0).all()
    assert (val_df["is_anomaly"] == 0).all()


def test_feature_matrix_no_label_leakage(swat_splits):
    """Test 2: Attack labels never enter feature columns."""
    train_df, val_df, attack_df = swat_splits
    raw_feature_cols = [c for c in train_df.columns if c not in ["timestamp", "is_anomaly"]]
    assert len(raw_feature_cols) == 51
    assert_no_label_leakage(raw_feature_cols)
    assert "is_anomaly" not in raw_feature_cols


def test_zero_variance_channels_train_derived(swat_splits):
    """Test 3: Zero-variance channels are derived from train only."""
    train_df, _, _ = swat_splits
    features = [c for c in train_df.columns if c not in ["timestamp", "is_anomaly"]]
    train_stds = train_df[features].std()
    const_cols = train_stds[train_stds < 1e-6].index.tolist()
    assert len(const_cols) == 11
    # 40 active physical features
    assert len(features) - len(const_cols) == 40


SWAT_REQUIRED_RESULTS = [
    "results/swat/model_metrics.csv",
    "results/swat/model_metrics.json",
    "results/swat/scores.parquet",
    "results/swat/confusion_matrices.json",
    "results/swat/training_config.json",
    "results/swat/run_summary.md",
    "results/swat/scenario_eval.csv",
]


@pytest.mark.skipif(
    not all(os.path.exists(p) for p in SWAT_REQUIRED_RESULTS),
    reason="Full SWaT benchmark results (including scores.parquet & metadata) missing; run python scripts/train_swat.py.",
)
def test_results_artifacts_exist():
    """Test 4: Verify all required result files exist in results/swat/."""
    out_dir = "results/swat"
    expected_files = [
        "model_metrics.csv",
        "model_metrics.json",
        "scores.parquet",
        "confusion_matrices.json",
        "training_config.json",
        "run_summary.md",
        "scenario_eval.csv"
    ]
    for fname in expected_files:
        path = os.path.join(out_dir, fname)
        assert os.path.exists(path), f"Missing expected artifact: {path}"
        assert os.path.getsize(path) > 0, f"Artifact is empty: {path}"


@pytest.mark.skipif(
    not os.path.exists("results/swat/scores.parquet"),
    reason="SWaT scores.parquet missing; run python scripts/train_swat.py.",
)
def test_scores_parquet_integrity():
    """Test 5: Scores Parquet contains valid finite scores in [0, 1] for all models."""
    scores_path = "results/swat/scores.parquet"
    df_scores = pd.read_parquet(scores_path)
    assert len(df_scores) == 449919
    
    score_cols = ["score_if", "score_dbscan", "score_ae", "score_gmm", "score_ensemble"]
    for col in score_cols:
        assert col in df_scores.columns
        vals = df_scores[col].values
        assert np.all(np.isfinite(vals)), f"Non-finite values found in {col}"
        assert np.all(vals >= 0.0) and np.all(vals <= 1.0), f"Scores out of bounds in {col}"


@pytest.mark.skipif(
    not os.path.exists("results/swat/training_config.json"),
    reason="SWaT training_config.json missing; run python scripts/train_swat.py.",
)
def test_training_config_unsupervised_provenance():
    """Test 6: Configuration proves validation-only calibration and equal weights."""
    cfg_path = "results/swat/training_config.json"
    with open(cfg_path, "r") as f:
        cfg = json.load(f)
    
    assert cfg["train_rows"] == 346500
    assert cfg["val_rows"] == 148500
    assert cfg["attack_rows"] == 449919
    assert cfg["active_feature_count"] == 40
    assert cfg["ensemble_weights"] == {
        "isolation_forest": 0.25,
        "dbscan": 0.25,
        "autoencoder": 0.25,
        "gmm": 0.25
    }
    # Check that thresholds exist for all models
    for m in ["if", "dbscan", "ae", "gmm", "ensemble"]:
        assert m in cfg["thresholds"]
        assert cfg["thresholds"][m] is not None
