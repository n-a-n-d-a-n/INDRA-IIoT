# Industrial Telemetry Ingestion Architecture (Phase 7)
**Design Specification & Protocol Security Boundaries**

---

## 1. Architectural Overview

INDRA-IIoT implements a layered telemetry ingestion architecture designed to bridge offline research testbeds, procedural simulations, and streaming protocol adapters while maintaining strict data integrity and network isolation.

```
+-----------------------------------------------------------------------------------------+
|                                    DATA SOURCES                                         |
+------------------------------+------------------------------+---------------------------+
| 1. Historical Parquet Replay | 2. Procedural Simulator      | 3. Streaming Adapter      |
|    - SWaT (449k rows)        |    - 97-Channel ICS Model    |    - Local TCP Port 9099  |
|    - WaDi (172k rows)        |    - 13 Anomaly Injectors    |    - JSON Telemetry Stream|
+------------------------------+------------------------------+---------------------------+
                                              |
                                              v
+-----------------------------------------------------------------------------------------+
|                    TELEMETRY INGESTION ADAPTER (`src/telemetry/adapter.py`)             |
+-----------------------------------------------------------------------------------------+
|  [Schema Validator]        -> Rejects non-finite values, missing keys, or bad types     |
|  [Timestamp Monotonicity]  -> Quarantines out-of-order packets                          |
|  [Bounded FIFO Buffer]     -> Configurable circular memory queue (prevents OOM)         |
|  [Rejection Audit Logger]  -> Records malformed packets with reason and sender ID       |
|  [Origin Tagging]          -> Labels source type (REPLAY vs SIMULATION vs STREAM)       |
+-----------------------------------------------------------------------------------------+
                                              |
                                              v
+-----------------------------------------------------------------------------------------+
|                               ANOMALY DETECTION & PIPELINE                              |
|  - Process Consistency Monitor (Pump/Valve Invariants)                                  |
|  - Multi-Model Anomaly Scoring (IF, AE, DBSCAN, GMM)                                    |
|  - Temporal Persistence Filter (k consecutive confirmation)                             |
|  - Interactive Dashboard / Incident Management Lifecycle                                |
+-----------------------------------------------------------------------------------------+
```

---

## 2. Standardized Telemetry Schema

Every observation ingested by `TelemetryIngestionAdapter` must conform to the following schema:

```json
{
  "timestamp": 1710000000.0,
  "source_id": "EDGE_GATEWAY_01",
  "dataset_id": "swat",
  "signal_name": "FIT101",
  "value": 2.451,
  "quality": "GOOD",
  "unit": "m3/h"
}
```

### Schema Validation Rules:
1. **`timestamp`**: Positive Unix timestamp (float). Must be strictly monotonic; out-of-order packets are routed to quarantine.
2. **`source_id`**: Non-empty identifier of the originating device or edge gateway.
3. **`signal_name`**: Tag name of the industrial channel (e.g. `FIT101`, `1_FIT_001_PV`).
4. **`value`**: Finite numeric value (float). Ingestion strictly rejects `NaN`, `+Inf`, `-Inf`, and non-numeric strings.
5. **`quality`**: OPC/SCADA-style quality flag. Must be one of `["GOOD", "BAD", "UNCERTAIN"]`.

---

## 3. Rejection & Quarantine Mechanisms

- **Malformed Packet Rejection**: When a payload violates the schema, it is rejected before entering the buffer, and an audit entry is created in `rejection_log` with:
  - Timestamp of receipt
  - Source IP / client identifier
  - Detailed technical rejection reason
  - Raw unparsed payload snippet
- **Out-of-Order Quarantine**: If an observation arrives with a timestamp earlier than previously ingested observations, it is quarantined to prevent temporal filter state corruption.
- **Circular Memory Buffer**: Telemetry is held in a bounded `collections.deque` (default: 1,000 items) ensuring constant memory consumption regardless of stream runtime.

---

## 4. Industrial Protocol Security & Boundaries

### ⚠️ Non-Negotiable Industrial Boundaries
1. **No Live PLC / Modbus / EtherNet-IP Connection**:
   - INDRA-IIoT currently ingests telemetry via historical authenticated datasets and local loopback TCP streaming.
   - It does **not** connect directly to physical programmable logic controllers (PLCs), remote terminal units (RTUs), or critical industrial fieldbuses.
2. **Read-Only / Decision-Support Operational Model**:
   - The platform acts strictly as an out-of-band monitoring and forensic analytics system.
   - It never writes control setpoints or actuation commands back to physical processes, eliminating the risk of accidental plant disruption.
3. **Air-Gapped / Diode Recommendation**:
   - In actual production deployment under ISA/IEC 62443 Level 3 / Purdue Model Level 3, all streaming telemetry should be ingested through unidirectional data diodes or read-only network TAPs.
