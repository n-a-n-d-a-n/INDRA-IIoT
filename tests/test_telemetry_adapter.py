"""Automated unit and protocol integration tests for Industrial Telemetry Adapter (Phase 7)."""
import json
import socket
import time
import pytest
import pandas as pd

from src.telemetry.adapter import (
    TelemetryIngestionAdapter,
    TelemetryRecord,
    TelemetrySourceType,
    LocalSocketTelemetryServer,
)

pytestmark = pytest.mark.unit


def test_valid_telemetry_ingestion():
    adapter = TelemetryIngestionAdapter(max_buffer_size=100)
    payload = {
        "timestamp": 1710000000.0,
        "source_id": "EDGE_GATEWAY_01",
        "dataset_id": "swat",
        "signal_name": "FIT101",
        "value": 2.45,
        "quality": "GOOD",
        "unit": "m3/h",
    }
    success = adapter.ingest(payload)
    assert success is True

    records = adapter.get_recent_records(10)
    assert len(records) == 1
    assert records[0].signal_name == "FIT101"
    assert records[0].value == 2.45
    assert records[0].quality == "GOOD"

    df = adapter.to_dataframe()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1


def test_schema_rejection_missing_fields_and_invalid_types():
    adapter = TelemetryIngestionAdapter(max_buffer_size=100)

    # 1. Missing signal_name
    assert adapter.ingest({"timestamp": 1710000001.0, "source_id": "DEV", "value": 1.0}) is False
    assert len(adapter.rejection_log) == 1
    assert "Missing required schema field: 'signal_name'" in adapter.rejection_log[0].reason

    # 2. Non-numeric value
    assert adapter.ingest({"timestamp": 1710000002.0, "source_id": "DEV", "signal_name": "P101", "value": "INVALID_STR"}) is False
    assert len(adapter.rejection_log) == 2

    # 3. Invalid quality string
    assert adapter.ingest({
        "timestamp": 1710000003.0,
        "source_id": "DEV",
        "signal_name": "P101",
        "value": 1.0,
        "quality": "SUPER_DUPER",
    }) is False
    assert len(adapter.rejection_log) == 3


def test_out_of_order_timestamp_handling():
    adapter = TelemetryIngestionAdapter(max_buffer_size=100, allow_out_of_order=False)

    # Ingest t = 100
    assert adapter.ingest({"timestamp": 100.0, "source_id": "S1", "signal_name": "LIT101", "value": 50.0}) is True

    # Ingest t = 105
    assert adapter.ingest({"timestamp": 105.0, "source_id": "S1", "signal_name": "LIT101", "value": 52.0}) is True

    # Ingest out-of-order t = 95 -> Must be rejected and quarantined
    assert adapter.ingest({"timestamp": 95.0, "source_id": "S1", "signal_name": "LIT101", "value": 48.0}) is False
    assert len(adapter.quarantine_log) == 1
    assert adapter.quarantine_log[0].timestamp == 95.0


def test_bounded_circular_buffering():
    adapter = TelemetryIngestionAdapter(max_buffer_size=5)
    for i in range(10):
        adapter.ingest({
            "timestamp": 1000.0 + i,
            "source_id": "S1",
            "signal_name": "FIT101",
            "value": float(i),
        })

    assert len(adapter.buffer) == 5
    # First buffered should be i=5 (1005.0), last should be i=9 (1009.0)
    assert adapter.buffer[0].timestamp == 1005.0
    assert adapter.buffer[-1].timestamp == 1009.0


def test_local_socket_streaming_server_protocol_integration():
    """Verify end-to-end real network socket ingestion via TCP client/server."""
    adapter = TelemetryIngestionAdapter(max_buffer_size=100, source_type=TelemetrySourceType.PROTOCOL_STREAM)
    server = LocalSocketTelemetryServer(adapter, host="127.0.0.1", port=9123)
    server.start()
    time.sleep(0.1)  # Allow socket bind and listen

    try:
        # Create client socket and send newline-delimited JSON packets
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client:
            client.connect(("127.0.0.1", 9123))
            for i in range(5):
                packet = {
                    "timestamp": 1720000000.0 + i,
                    "source_id": "REMOTE_GATEWAY_TCP",
                    "dataset_id": "wadi",
                    "signal_name": "1_FIT_001_PV",
                    "value": 1.85 + (i * 0.01),
                    "quality": "GOOD",
                }
                client.sendall((json.dumps(packet) + "\n").encode("utf-8"))

        # Wait briefly for packet processing
        time.sleep(0.2)

        stats = adapter.get_statistics()
        assert stats["buffered_count"] == 5
        assert stats["total_received"] == 5
        assert stats["rejected_count"] == 0

        records = adapter.get_recent_records(5)
        assert len(records) == 5
        assert records[0].source_id == "REMOTE_GATEWAY_TCP"
    finally:
        server.stop()
