import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.generator.process_simulator import ProcessSimulator, RegimeSchedule
from src.data.generator.anomalies import AnomalyInjector, ANOMALY_TYPES
from src.data.validation.schema import validate_schema, feature_columns, assert_no_label_leakage
from src.utils.config import load_config
from src.data.generator.generate import generate_dataset

pytestmark = pytest.mark.unit


def _small_schedule():
    return RegimeSchedule.from_config(
        [["startup", "30s"], ["normal", "5m"], ["high_load", "1m"], ["shutdown", "30s"]]
    )


def test_regime_schedule_total_seconds():
    sched = _small_schedule()
    assert sched.total_seconds() == 30 + 300 + 60 + 30


def test_regime_schedule_modes_in_range():
    sched = _small_schedule()
    for t in range(0, sched.total_seconds(), 7):
        mode, target, progress = sched.mode_and_target_at(t)
        assert mode in {"startup", "normal", "high_load", "shutdown"}
        assert 0.0 <= target <= 1.0
        assert 0.0 <= progress <= 1.0


def test_simulator_shape_and_columns():
    sim = ProcessSimulator(n_trains=4, duration_s=600, freq_s=1, seed=1, regime_schedule=_small_schedule())
    df = sim.generate()
    assert len(df) == 600
    expected_tags = sim.all_sensor_names()
    for tag in expected_tags:
        assert tag in df.columns
    assert "timestamp" in df.columns
    assert "operating_mode" in df.columns
    assert df["timestamp"].is_monotonic_increasing
    assert not df["timestamp"].duplicated().any()


def test_simulator_deterministic_given_seed():
    sched = _small_schedule()
    sim1 = ProcessSimulator(n_trains=3, duration_s=300, freq_s=1, seed=7, regime_schedule=sched)
    sim2 = ProcessSimulator(n_trains=3, duration_s=300, freq_s=1, seed=7, regime_schedule=sched)
    df1 = sim1.generate()
    df2 = sim2.generate()
    pd.testing.assert_frame_equal(df1, df2)


def test_simulator_different_seed_differs():
    sched = _small_schedule()
    sim1 = ProcessSimulator(n_trains=3, duration_s=300, freq_s=1, seed=1, regime_schedule=sched)
    sim2 = ProcessSimulator(n_trains=3, duration_s=300, freq_s=1, seed=2, regime_schedule=sched)
    df1 = sim1.generate()
    df2 = sim2.generate()
    assert not df1["FIT_101"].equals(df2["FIT_101"])


def test_correlated_sensors_are_actually_correlated():
    """Flow and pressure downstream of the same pump should be strongly correlated,
    which is the whole point of simulating a coherent process rather than iid columns."""
    sim = ProcessSimulator(n_trains=2, duration_s=3600, freq_s=1, seed=3, regime_schedule=_small_schedule())
    df = sim.generate()
    corr = df["FIT_101"].corr(df["PIT_101"])
    assert corr > 0.5


def test_tank_level_stays_in_equilibrium_band():
    """Regression check for a bug where tank level saturated at its clip bound
    instead of equilibrating around the controller setpoint."""
    sim = ProcessSimulator(n_trains=2, duration_s=7200, freq_s=1, seed=5, regime_schedule=_small_schedule())
    df = sim.generate()
    level = df["LIT_101"].iloc[1000:]  # skip initial transient
    assert level.min() > 20
    assert level.max() < 90


def test_anomaly_injector_produces_events_within_bounds():
    sim = ProcessSimulator(n_trains=3, duration_s=3600, freq_s=1, seed=9, regime_schedule=_small_schedule())
    df = sim.generate()
    injector = AnomalyInjector(seed=9)
    out, events = injector.inject(df, anomaly_types=ANOMALY_TYPES, max_anomaly_fraction=0.1)
    assert out["is_anomaly"].mean() <= 0.15  # some slack over budget due to greedy accept loop
    assert len(events) > 0
    assert set(events["anomaly_type"]).issubset(set(ANOMALY_TYPES))
    for _, row in events.iterrows():
        assert 0 <= row["start_idx"] < row["end_idx"] <= len(out)


def test_anomaly_injection_deterministic_given_seed():
    sim = ProcessSimulator(n_trains=2, duration_s=1800, freq_s=1, seed=11, regime_schedule=_small_schedule())
    df = sim.generate()
    inj1 = AnomalyInjector(seed=11)
    inj2 = AnomalyInjector(seed=11)
    out1, ev1 = inj1.inject(df, anomaly_types=ANOMALY_TYPES, max_anomaly_fraction=0.1)
    out2, ev2 = inj2.inject(df, anomaly_types=ANOMALY_TYPES, max_anomaly_fraction=0.1)
    pd.testing.assert_frame_equal(out1, out2)
    pd.testing.assert_frame_equal(ev1, ev2)


def test_missing_sensor_produces_nans():
    sim = ProcessSimulator(n_trains=2, duration_s=1800, freq_s=1, seed=13, regime_schedule=_small_schedule())
    df = sim.generate()
    injector = AnomalyInjector(seed=13)
    out, events = injector.inject(df, anomaly_types=["missing_sensor"], max_anomaly_fraction=0.2)
    if len(events):
        assert out[feature_columns(out)].isna().any().any()


def test_schema_validation_catches_label_leakage():
    with pytest.raises(ValueError):
        assert_no_label_leakage(["FIT_101", "is_anomaly"])
    # should not raise
    assert_no_label_leakage(["FIT_101", "PIT_101"])


def test_dataset_loader_interface(tmp_path):
    import os
    from src.data.loaders.synthetic_loader import load_dataset

    synth_path = "data/raw/synthetic/synthetic_dataset.parquet"
    if not os.path.exists(synth_path):
        # Self-contained synthetic generation in tmp_path when pre-generated dataset is absent
        cfg = load_config(
            "configs/default.yaml",
            "configs/synthetic.yaml",
            overrides={"generator": {"duration": "5m", "n_trains": 2}},
        )
        df_tmp, _, _ = generate_dataset(cfg)
        tmp_parquet = tmp_path / "synthetic_dataset.parquet"
        df_tmp.to_parquet(tmp_parquet, index=False)
        synth_path = str(tmp_parquet)

    ds = load_dataset("synthetic", path=synth_path)
    assert ds.name == "synthetic"
    assert len(ds) == len(ds.df)
    assert "is_anomaly" in ds.label_cols
    assert "FIT_101" in ds.feature_cols
    for label in ds.label_cols:
        assert label not in ds.feature_cols

    if os.path.exists("data/processed/swat/normal.parquet"):
        ds_swat = load_dataset("swat")
        assert ds_swat.name == "swat_normal"
        assert len(ds_swat.feature_cols) == 51

    if os.path.exists("data/processed/wadi/normal.parquet"):
        ds_wadi = load_dataset("wadi")
        assert ds_wadi.name == "wadi_normal"
        assert len(ds_wadi.feature_cols) == 127

    with pytest.raises(FileNotFoundError):
        load_dataset("swat", path="data/processed/swat/nonexistent.parquet")
    with pytest.raises(FileNotFoundError):
        load_dataset("wadi", path="data/processed/wadi/nonexistent.parquet")


def test_full_generate_dataset_pipeline_small():
    cfg = load_config(
        "configs/default.yaml",
        "configs/synthetic.yaml",
        overrides={"generator": {"duration": "20m", "n_trains": 3}},
    )
    df, events_df, meta = generate_dataset(cfg)
    warnings = validate_schema(df)
    assert meta["n_rows"] == len(df)
    assert meta["anomaly_fraction"] < 0.30
    # A 20-minute smoke run is short enough that the "expected 50-100+ sensors"
    # warning is acceptable; we only assert there's no *structural* problem.
    structural_warnings = [w for w in warnings if "sensor columns" not in w]
    assert structural_warnings == []
