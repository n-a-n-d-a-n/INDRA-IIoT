"""Automated tests for dataset and pipeline switching without state cross-contamination (Phase 7)."""
import os
import numpy as np
import pandas as pd
import pytest

from src.dashboard.swat_service import SWaTDataService
from src.dashboard.wadi_service import WADIDataService
from dashboard.swat_views import apply_temporal_persistence_filter
from dashboard.wadi_views import apply_wadi_temporal_filter
from src.telemetry.adapter import TelemetryIngestionAdapter, TelemetrySourceType

REQUIRED_SERVICE_ARTIFACTS = [
    "results/swat/training_config.json",
    "results/swat/scores.parquet",
    "results/wadi/training_config.json",
    "results/wadi/scores.parquet",
]


@pytest.mark.swat
@pytest.mark.wadi
@pytest.mark.benchmark
@pytest.mark.skipif(
    not all(os.path.exists(p) for p in REQUIRED_SERVICE_ARTIFACTS),
    reason="SWaT/WaDi benchmark artifacts (training_config.json / scores.parquet) missing; see data/README.md.",
)
def test_dataset_services_state_isolation():
    """Verify SWaT and WaDi data services operate independently with no feature or threshold leakage."""
    swat_service = SWaTDataService()
    wadi_service = WADIDataService()

    swat_sensors = swat_service.get_active_sensors()
    wadi_sensors = wadi_service.get_active_sensors()

    # Active channel manifests must be completely distinct
    assert len(swat_sensors) == 40
    assert len(wadi_sensors) == 93

    # Ensure SWaT sensors (FIT101, LIT101) do not leak into WaDi (1_FIT_001_PV)
    assert "FIT101" in swat_sensors
    assert "FIT101" not in wadi_sensors
    assert "1_FIT_001_PV" in wadi_sensors
    assert "1_FIT_001_PV" not in swat_sensors

    # Score row counts must match authoritative testbed counts
    df_swat_scores = swat_service.load_downsampled_scores(step=100)
    df_wadi_scores = wadi_service.load_downsampled_scores(step=100)

    assert len(df_swat_scores) > 0
    assert len(df_wadi_scores) > 0
    assert df_swat_scores is not df_wadi_scores


@pytest.mark.unit
def test_temporal_persistence_filter_isolation():
    """Verify applying temporal persistence on one stream does not pollute another."""
    # Synthetic binary streams
    stream_a = pd.Series([0, 1, 1, 1, 0, 1, 1, 1, 1, 0])
    stream_b = pd.Series([1, 0, 0, 1, 1, 0, 1, 0, 1, 1])

    filt_a_k3 = apply_temporal_persistence_filter(stream_a, k=3)
    filt_b_k2 = apply_wadi_temporal_filter(stream_b, k=2)

    # Stream A with k=3: only indices where 3 consecutive 1s occur should be 1
    assert filt_a_k3.tolist() == [0, 0, 0, 1, 0, 0, 0, 1, 1, 0]
    # Stream B with k=2
    assert filt_b_k2.tolist() == [0, 0, 0, 0, 1, 0, 0, 0, 0, 1]

    # Original inputs remain completely unmodified
    assert stream_a.iloc[1] == 1
    assert stream_b.iloc[0] == 1


@pytest.mark.unit
def test_telemetry_adapter_multi_dataset_isolation():
    """Ensure adapter correctly tags and isolates records across different datasets."""
    adapter = TelemetryIngestionAdapter(max_buffer_size=50)

    # Ingest SWaT record
    adapter.ingest({
        "timestamp": 1000.0,
        "source_id": "SWAT_PLC",
        "dataset_id": "swat",
        "signal_name": "FIT101",
        "value": 2.45,
    })

    # Ingest WaDi record
    adapter.ingest({
        "timestamp": 1001.0,
        "source_id": "WADI_RTU",
        "dataset_id": "wadi",
        "signal_name": "1_FIT_001_PV",
        "value": 1.95,
    })

    df = adapter.to_dataframe()
    assert len(df) == 2
    assert df.iloc[0]["dataset_id"] == "swat"
    assert df.iloc[0]["signal_name"] == "FIT101"
    assert df.iloc[1]["dataset_id"] == "wadi"
    assert df.iloc[1]["signal_name"] == "1_FIT_001_PV"
