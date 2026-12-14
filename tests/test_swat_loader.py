"""Tests for SWaT dataset loader and Parquet dataset integrity."""
import os
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.loaders.swat_loader import SWaTLoader
from src.data.loaders.base import Dataset
from src.data.validation.schema import assert_no_label_leakage, feature_columns


pytestmark = pytest.mark.swat


@pytest.fixture(scope="module")
def swat_normal():
    path = "data/processed/swat/normal.parquet"
    if not os.path.exists(path):
        pytest.skip(f"Proprietary SWaT Parquet missing at '{path}'; see data/README.md.")
    loader = SWaTLoader()
    return loader.load(split="normal")


@pytest.fixture(scope="module")
def swat_attack():
    path = "data/processed/swat/attack.parquet"
    if not os.path.exists(path):
        pytest.skip(f"Proprietary SWaT Parquet missing at '{path}'; see data/README.md.")
    loader = SWaTLoader()
    return loader.load(split="attack")


def test_swat_normal_returns_dataset(swat_normal):
    assert isinstance(swat_normal, Dataset)
    assert swat_normal.name == "swat_normal"
    assert len(swat_normal) == 495000


def test_swat_attack_returns_dataset(swat_attack):
    assert isinstance(swat_attack, Dataset)
    assert swat_attack.name == "swat_attack"
    assert len(swat_attack) == 449919


def test_swat_feature_count(swat_normal, swat_attack):
    assert len(swat_normal.feature_cols) == 51
    assert len(swat_attack.feature_cols) == 51
    assert swat_normal.feature_cols == swat_attack.feature_cols


def test_swat_label_columns(swat_normal, swat_attack):
    assert swat_normal.label_cols == ["is_anomaly"]
    assert swat_attack.label_cols == ["is_anomaly"]


def test_swat_timestamp_validity(swat_normal, swat_attack):
    for ds in [swat_normal, swat_attack]:
        df = ds.df
        assert "timestamp" in df.columns
        assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])
        assert df["timestamp"].is_monotonic_increasing
        assert df["timestamp"].duplicated().sum() == 0


def test_swat_cadence_1hz(swat_normal, swat_attack):
    # Normal is 100% continuous 1.0s
    norm_deltas = swat_normal.df["timestamp"].diff().dropna().dt.total_seconds()
    assert (norm_deltas == 1.0).all()
    
    # Attack has exactly 1 documented gap of 82s on 2015-12-31 21:00:36
    atk_deltas = swat_attack.df["timestamp"].diff().dropna().dt.total_seconds()
    non_1s = atk_deltas[atk_deltas != 1.0]
    assert len(non_1s) == 1
    assert non_1s.iloc[0] == 82.0
    assert (atk_deltas == 1.0).sum() == 449917


def test_swat_normal_labels_are_zero(swat_normal):
    assert (swat_normal.df["is_anomaly"] == 0).all()


def test_swat_attack_labels_distribution(swat_attack):
    labels = swat_attack.df["is_anomaly"].unique()
    assert set(labels) == {0, 1}
    # Check non-trivial count of anomalies
    anomaly_count = (swat_attack.df["is_anomaly"] == 1).sum()
    assert 50000 <= anomaly_count <= 60000


def test_swat_no_label_leakage(swat_normal, swat_attack):
    for ds in [swat_normal, swat_attack]:
        # assert_no_label_leakage must succeed on feature_cols
        assert_no_label_leakage(ds.feature_cols)
        assert "is_anomaly" not in ds.feature_cols
        assert "Normal/Attack" not in ds.feature_cols
        assert "timestamp" not in ds.feature_cols


def test_swat_features_numeric(swat_normal, swat_attack):
    for ds in [swat_normal, swat_attack]:
        for col in ds.feature_cols:
            assert pd.api.types.is_numeric_dtype(ds.df[col]), f"Column {col} is not numeric"
            assert not ds.df[col].isna().any(), f"Column {col} has unexpected NaNs"
