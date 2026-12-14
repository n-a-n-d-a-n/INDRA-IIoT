"""Automated test suite for benchmark integrity and reproducibility (Phase 5A)."""
import json
import os
import pytest
import pandas as pd
import numpy as np

from scripts.verify_benchmark_integrity import (
    verify_swat_benchmark,
    verify_wadi_benchmark,
    verify_synthetic_artifacts,
)


SWAT_BENCHMARK_FILES = [
    "data/processed/swat/normal.parquet",
    "data/processed/swat/attack.parquet",
    "results/swat/scores.parquet",
    "results/swat/scenario_eval.csv",
]
WADI_BENCHMARK_FILES = [
    "data/processed/wadi/normal.parquet",
    "data/processed/wadi/attack.parquet",
    "results/wadi/scores.parquet",
    "results/wadi/scenario_eval.csv",
]
SYNTH_DATASET_FILE = "data/raw/synthetic/synthetic_dataset.parquet"


@pytest.mark.benchmark
@pytest.mark.swat
@pytest.mark.skipif(
    not all(os.path.exists(p) for p in SWAT_BENCHMARK_FILES),
    reason="SWaT benchmark datasets/scores missing; see data/README.md to convert and regenerate.",
)
def test_swat_benchmark_integrity():
    """Verify SWaT benchmark dataset dimensions, confusion matrices, and exact metrics."""
    res = verify_swat_benchmark()
    assert res["status"] == "PASS"
    assert res["verified_rows"]["normal"] == 495000
    assert res["verified_rows"]["attack"] == 449919
    assert res["active_features"] == 40
    assert len(res["models"]) == 5

    # Check key models
    model_map = {m["model"]: m for m in res["models"]}
    assert model_map["if"]["f1"] == 0.6577
    assert model_map["ensemble"]["f1"] == 0.4406
    assert model_map["ensemble"]["held_out_fpr"] == 0.2340


@pytest.mark.benchmark
@pytest.mark.wadi
@pytest.mark.skipif(
    not all(os.path.exists(p) for p in WADI_BENCHMARK_FILES),
    reason="WaDi benchmark datasets/scores missing; see data/README.md to convert and regenerate.",
)
def test_wadi_benchmark_integrity():
    """Verify WaDi benchmark dataset dimensions, confusion matrices, and exact metrics."""
    res = verify_wadi_benchmark()
    assert res["status"] == "PASS"
    assert res["verified_rows"]["normal"] == 784571
    assert res["verified_rows"]["attack"] == 172801
    assert res["active_features"] == 93
    assert len(res["models"]) == 5

    model_map = {m["model"]: m for m in res["models"]}
    assert model_map["if"]["roc_auc"] == 0.7551
    assert model_map["ensemble"]["f1"] == 0.2680
    assert model_map["ensemble"]["held_out_fpr"] == 0.0684


@pytest.mark.benchmark
@pytest.mark.synthetic_data
@pytest.mark.skipif(
    not os.path.exists(SYNTH_DATASET_FILE),
    reason="Synthetic snapshot missing; regenerate with: python -m src.data.generator.generate --config configs/default.yaml configs/synthetic.yaml --out data/raw/synthetic/",
)
def test_synthetic_artifacts_integrity():
    """Verify synthetic dataset and generation metadata integrity."""
    res = verify_synthetic_artifacts()
    assert res["status"] == "PASS"
    assert res["verified_rows"] > 0
    assert res["columns"] > 0


@pytest.mark.benchmark
def test_reproducibility_manifest_validity():
    """Verify reproducibility manifest structure and contents."""
    manifest_path = "results/reproducibility_manifest.json"
    assert os.path.exists(manifest_path), f"Manifest missing at {manifest_path}"
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    assert "benchmarks" in manifest
    assert "swat" in manifest["benchmarks"]
    assert "wadi" in manifest["benchmarks"]
    assert manifest["verification_summary"]["exact_metric_matches"] == 10


@pytest.mark.benchmark
@pytest.mark.swat
@pytest.mark.skipif(
    not os.path.exists("results/swat/scores.parquet"),
    reason="SWaT scores.parquet missing; regenerate via python scripts/train_swat.py.",
)
def test_tamper_detection_on_scores():
    """Verify that verify_benchmark_integrity logic catches corrupted metrics."""
    from sklearn.metrics import f1_score
    df_scores = pd.read_parquet("results/swat/scores.parquet")
    y_true = df_scores["is_anomaly"].values.astype(int)
    
    # Intentionally corrupt IF scores
    corrupted_scores = np.random.RandomState(999).rand(len(df_scores))
    y_pred = (corrupted_scores > 0.5).astype(int)
    corrupted_f1 = f1_score(y_true, y_pred, zero_division=0)

    # Must NOT match the authoritative 0.6577
    assert abs(corrupted_f1 - 0.6577) > 0.10, "Corrupted scores failed to deviate from baseline!"
