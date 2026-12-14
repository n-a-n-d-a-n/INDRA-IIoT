"""Industrial Telemetry Ingestion Adapter and Socket Demonstration (Phase 7).

Provides safe, schema-validated telemetry ingestion with:
1. Strict schema validation (timestamp, source_id, signal_name, value, quality).
2. Out-of-order timestamp detection and quarantined logging.
3. Bounded circular buffering to prevent memory exhaustion.
4. Logging of rejected messages with audit reasons.
5. Distinct visible source indicators:
   - HISTORICAL_REPLAY: Precomputed testbed benchmark parquet streams.
   - LOCAL_SIMULATION: Procedural in-process synthetic process generator.
   - PROTOCOL_STREAM: Live local socket / network protocol ingestion.
6. Local streaming socket server/client for real network integration demonstration.
"""
from __future__ import annotations

import collections
import json
import math
import socket
import threading
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple, Union

import pandas as pd


class TelemetrySourceType(str, Enum):
    HISTORICAL_REPLAY = "HISTORICAL_REPLAY"
    LOCAL_SIMULATION = "LOCAL_SIMULATION"
    PROTOCOL_STREAM = "PROTOCOL_STREAM"


@dataclass
class TelemetryRecord:
    """Standardized industrial telemetry observation payload."""
    timestamp: float  # Unix timestamp in seconds
    source_id: str    # e.g. "EDGE_GATEWAY_01", "SIMULATOR_V1"
    dataset_id: str   # "swat", "wadi", "synthetic", "custom"
    signal_name: str  # Channel tag e.g. "FIT101", "1_FIT_001_PV"
    value: float      # Numeric process variable or actuator status
    quality: str = "GOOD"  # "GOOD", "BAD", "UNCERTAIN"
    unit: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RejectionRecord:
    """Audit entry for malformed or rejected telemetry packets."""
    received_at: float
    raw_payload: Any
    reason: str
    source_ip_or_id: str


class TelemetryIngestionAdapter:
    """Validates, orders, and buffers streaming industrial telemetry packets."""

    def __init__(
        self,
        max_buffer_size: int = 1000,
        source_type: TelemetrySourceType = TelemetrySourceType.PROTOCOL_STREAM,
        allow_out_of_order: bool = False
    ):
        self.max_buffer_size = max_buffer_size
        self.source_type = source_type
        self.allow_out_of_order = allow_out_of_order

        self.buffer: Deque[TelemetryRecord] = collections.deque(maxlen=max_buffer_size)
        self.rejection_log: Deque[RejectionRecord] = collections.deque(maxlen=500)
        self.quarantine_log: Deque[TelemetryRecord] = collections.deque(maxlen=500)

        self._last_timestamp: float = -1.0
        self._total_received: int = 0
        self._lock = threading.Lock()

    @property
    def source_indicator_badge(self) -> Dict[str, str]:
        """Return human-readable metadata distinguishing stream origin."""
        if self.source_type == TelemetrySourceType.HISTORICAL_REPLAY:
            return {
                "badge": "📼 HISTORICAL BENCHMARK REPLAY",
                "description": "Playing precomputed authoritative testbed records from disk.",
                "color": "#1f77b4"
            }
        elif self.source_type == TelemetrySourceType.LOCAL_SIMULATION:
            return {
                "badge": "🧪 LOCAL PROCESS SIMULATION",
                "description": "Procedural mathematical multi-train ICS generator.",
                "color": "#ff7f0e"
            }
        else:
            return {
                "badge": "⚡ PROTOCOL TELEMETRY INGESTION",
                "description": "Live local network socket stream (TCP/JSON protocol adapter).",
                "color": "#2ca02c"
            }

    def validate_payload(self, data: Dict[str, Any]) -> Tuple[bool, str, Optional[TelemetryRecord]]:
        """Validate an incoming payload against the industrial telemetry schema."""
        if not isinstance(data, dict):
            return False, "Payload must be a JSON dictionary", None

        # Check required fields
        required = ["timestamp", "source_id", "signal_name", "value"]
        for req in required:
            if req not in data:
                return False, f"Missing required schema field: '{req}'", None

        # Validate timestamp
        raw_ts = data["timestamp"]
        try:
            ts = float(raw_ts)
            if math.isnan(ts) or math.isinf(ts) or ts <= 0:
                return False, f"Invalid numeric timestamp: {raw_ts}", None
        except (ValueError, TypeError):
            return False, f"Timestamp cannot be parsed to float: {raw_ts}", None

        # Validate numeric value
        raw_val = data["value"]
        try:
            val = float(raw_val)
            if math.isnan(val) or math.isinf(val):
                return False, f"Invalid non-finite signal value: {raw_val}", None
        except (ValueError, TypeError):
            return False, f"Signal value cannot be parsed to float: {raw_val}", None

        # Validate quality
        quality = str(data.get("quality", "GOOD")).upper()
        if quality not in ["GOOD", "BAD", "UNCERTAIN"]:
            return False, f"Invalid quality flag '{quality}'. Must be GOOD, BAD, or UNCERTAIN", None

        record = TelemetryRecord(
            timestamp=ts,
            source_id=str(data["source_id"]),
            dataset_id=str(data.get("dataset_id", "custom")),
            signal_name=str(data["signal_name"]),
            value=val,
            quality=quality,
            unit=str(data.get("unit", ""))
        )
        return True, "", record

    def ingest(self, payload: Union[Dict[str, Any], str], source_sender: str = "local") -> bool:
        """Ingest, validate, and buffer a telemetry packet."""
        with self._lock:
            self._total_received += 1
            now = time.time()

            if isinstance(payload, str):
                try:
                    data = json.loads(payload)
                except Exception as e:
                    self.rejection_log.append(RejectionRecord(
                        received_at=now, raw_payload=payload, reason=f"JSON parse error: {str(e)}", source_ip_or_id=source_sender
                    ))
                    return False
            else:
                data = payload

            is_valid, reason, record = self.validate_payload(data)
            if not is_valid or record is None:
                self.rejection_log.append(RejectionRecord(
                    received_at=now, raw_payload=payload, reason=reason, source_ip_or_id=source_sender
                ))
                return False

            # Check timestamp ordering
            if not self.allow_out_of_order and self._last_timestamp > 0 and record.timestamp < self._last_timestamp:
                self.quarantine_log.append(record)
                self.rejection_log.append(RejectionRecord(
                    received_at=now,
                    raw_payload=payload,
                    reason=f"Out-of-order timestamp: {record.timestamp} < last_seen {self._last_timestamp}",
                    source_ip_or_id=source_sender
                ))
                return False

            self._last_timestamp = max(self._last_timestamp, record.timestamp)
            self.buffer.append(record)
            return True

    def get_recent_records(self, n: int = 50) -> List[TelemetryRecord]:
        """Return the N most recent records."""
        with self._lock:
            buf_list = list(self.buffer)
            return buf_list[-n:]

    def to_dataframe(self) -> pd.DataFrame:
        """Convert current buffered observations into a pandas DataFrame."""
        with self._lock:
            if not self.buffer:
                return pd.DataFrame()
            return pd.DataFrame([r.to_dict() for r in self.buffer])

    def get_statistics(self) -> Dict[str, Any]:
        """Return operational throughput and rejection statistics."""
        with self._lock:
            return {
                "total_received": self._total_received,
                "buffered_count": len(self.buffer),
                "rejected_count": len(self.rejection_log),
                "quarantined_out_of_order": len(self.quarantine_log),
                "buffer_capacity": self.max_buffer_size,
                "source_type": self.source_type.value,
            }


class LocalSocketTelemetryServer:
    """Lightweight localhost TCP socket server for live protocol ingestion demonstration."""

    def __init__(self, adapter: TelemetryIngestionAdapter, host: str = "127.0.0.1", port: int = 9099):
        self.adapter = adapter
        self.host = host
        self.port = port
        self.is_running = False
        self._server_socket: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Start listening for telemetry clients in a background daemon thread."""
        self._server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server_socket.bind((self.host, self.port))
        self._server_socket.listen(5)
        self.is_running = True

        self._thread = threading.Thread(target=self._listen_loop, daemon=True)
        self._thread.start()

    def _listen_loop(self) -> None:
        while self.is_running and self._server_socket:
            try:
                self._server_socket.settimeout(1.0)
                client_sock, addr = self._server_socket.accept()
                client_thread = threading.Thread(
                    target=self._handle_client, args=(client_sock, f"{addr[0]}:{addr[1]}"), daemon=True
                )
                client_thread.start()
            except socket.timeout:
                continue
            except Exception:
                break

    def _handle_client(self, client_sock: socket.socket, addr_str: str) -> None:
        buffer_str = ""
        with client_sock:
            while self.is_running:
                try:
                    data = client_sock.recv(4096)
                    if not data:
                        break
                    buffer_str += data.decode("utf-8")
                    while "\n" in buffer_str:
                        line, buffer_str = buffer_str.split("\n", 1)
                        line = line.strip()
                        if line:
                            self.adapter.ingest(line, source_sender=addr_str)
                except Exception:
                    break

    def stop(self) -> None:
        """Stop server socket and join listener thread."""
        self.is_running = False
        if self._server_socket:
            try:
                self._server_socket.close()
            except Exception:
                pass
        self._server_socket = None
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
