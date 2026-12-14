"""Tests for WaDi dataset loader and Parquet dataset integrity."""
import os
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.loaders.wadi_loader import WADILoader
from src.data.loaders.base import Dataset
from src.data.validation.schema import assert_no_label_leakage


pytestmark = pytest.mark.wadi


@pytest.fixture(scope="module")
def wadi_normal():
    path = "data/processed/wadi/normal.parquet"
    if not os.path.exists(path):
        pytest.skip(f"Proprietary WaDi Parquet missing at '{path}'; see data/README.md.")
    loader = WADILoader()
    return loader.load(split="normal")


@pytest.fixture(scope="module")
def wadi_attack():
    path = "data/processed/wadi/attack.parquet"
    if not os.path.exists(path):
        pytest.skip(f"Proprietary WaDi Parquet missing at '{path}'; see data/README.md.")
    loader = WADILoader()
    return loader.load(split="attack")


def test_wadi_normal_returns_dataset(wadi_normal):
    """Test 1: Loader returns Dataset with 784,571 rows."""
    assert isinstance(wadi_normal, Dataset)
    assert wadi_normal.name == "wadi_normal"
    assert len(wadi_normal) == 784571


def test_wadi_attack_returns_dataset(wadi_attack):
    """Test: Loader returns Dataset with 172,801 rows."""
    assert isinstance(wadi_attack, Dataset)
    assert wadi_attack.name == "wadi_attack"
    assert len(wadi_attack) == 172801


def test_wadi_feature_count(wadi_normal, wadi_attack):
    """Test 2: Exactly 127 physical process variables."""
    assert len(wadi_normal.feature_cols) == 127
    assert len(wadi_attack.feature_cols) == 127
    assert wadi_normal.feature_cols == wadi_attack.feature_cols


def test_wadi_label_columns(wadi_normal, wadi_attack):
    """Test 3: Label column is is_anomaly."""
    assert wadi_normal.label_cols == ["is_anomaly"]
    assert wadi_attack.label_cols == ["is_anomaly"]


def test_wadi_timestamp_validity(wadi_normal, wadi_attack):
    """Test 4 & 5: Timestamps exist, are datetime, monotonic, no duplicates."""
    for ds in [wadi_normal, wadi_attack]:
        df = ds.df
        assert "timestamp" in df.columns
        assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])
        assert df["timestamp"].is_monotonic_increasing
        assert df["timestamp"].duplicated().sum() == 0


def test_wadi_normal_reconstruction_and_gap(wadi_normal):
    """Test 6: Row-derived reconstruction with legitimate plant shutdown gap."""
    df = wadi_normal.df
    # Starts at 2017-09-25 18:00:00
    assert df["timestamp"].iloc[0] == pd.Timestamp("2017-09-25 18:00:00")
    
    # Segment 1 is 335,999 continuous 1s rows
    seg1_deltas = df["timestamp"].iloc[:335999].diff().dropna().dt.total_seconds()
    assert (seg1_deltas == 1.0).all()
    assert df["timestamp"].iloc[335998] == pd.Timestamp("2017-09-29 15:19:58")
    
    # Documented plant shutdown gap over the weekend: 73h 20m 1s
    gap_seconds = (df["timestamp"].iloc[335999] - df["timestamp"].iloc[335998]).total_seconds()
    assert gap_seconds == 264001.0  # 73 hours, 20 minutes, 1 second
    assert df["timestamp"].iloc[335999] == pd.Timestamp("2017-10-02 16:39:59")
    
    # Segment 2 is 448,572 continuous 1s rows
    seg2_deltas = df["timestamp"].iloc[335999:].diff().dropna().dt.total_seconds()
    assert (seg2_deltas == 1.0).all()
    assert df["timestamp"].iloc[-1] == pd.Timestamp("2017-10-07 21:16:10")


def test_wadi_normal_labels_are_zero(wadi_normal):
    """Test 7: Normal dataset contains only label 0."""
    assert (wadi_normal.df["is_anomaly"] == 0).all()


def test_wadi_attack_labels_distribution(wadi_attack):
    """Test 8: Attack dataset contains labels 0 and 1 with exact counts."""
    labels = wadi_attack.df["is_anomaly"].value_counts().to_dict()
    assert set(labels.keys()) == {0, 1}
    assert labels[0] == 162824
    assert labels[1] == 9977


def test_wadi_no_label_leakage(wadi_normal, wadi_attack):
    """Test 9: Labels are not present in feature columns."""
    for ds in [wadi_normal, wadi_attack]:
        assert_no_label_leakage(ds.feature_cols)
        assert "is_anomaly" not in ds.feature_cols
        assert "Attack LABLE" not in ds.feature_cols
        assert "Attack LABLE (1:No Attack, -1:Attack)" not in ds.feature_cols
        assert "Row" not in ds.feature_cols
        assert "Date" not in ds.feature_cols
        assert "Time" not in ds.feature_cols
        assert "timestamp" not in ds.feature_cols


def test_wadi_features_numeric(wadi_normal, wadi_attack):
    """Test 10: All physical variables are numeric."""
    for ds in [wadi_normal, wadi_attack]:
        for col in ds.feature_cols:
            assert pd.api.types.is_numeric_dtype(ds.df[col]), f"Column {col} is not numeric"


def test_wadi_hour_rollover(wadi_normal, wadi_attack):
    """Test 11: Reconstructed timestamps survive hour boundaries without reset."""
    for ds in [wadi_normal, wadi_attack]:
        df = ds.df
        # Check hour transitions around row 3600 (index 3599 -> 3600)
        t_before = df["timestamp"].iloc[3599]
        t_after = df["timestamp"].iloc[3600]
        assert (t_after - t_before).total_seconds() == 1.0
        assert t_before.minute == 59 and t_before.second == 59
        assert t_after.minute == 0 and t_after.second == 0
        assert (t_after.hour - t_before.hour) % 24 == 1


def test_wadi_date_rollover(wadi_normal):
    """Test 12: Timestamps handle date rollover smoothly (e.g. 21,600s after 18:00 is midnight)."""
    df = wadi_normal.df
    # 18:00 to 00:00 next day is exactly 6 hours = 21,600 seconds
    t_235959 = df["timestamp"].iloc[21599]
    t_000000 = df["timestamp"].iloc[21600]
    assert t_235959 == pd.Timestamp("2017-09-25 23:59:59")
    assert t_000000 == pd.Timestamp("2017-09-26 00:00:00")
    assert (t_000000 - t_235959).total_seconds() == 1.0
