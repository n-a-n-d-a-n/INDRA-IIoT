# INDRA-IIoT System Architecture

**INDRA-IIoT** (*Intelligent Networked Detection & Resilient Analytics for Industrial IoT*) is a modular, zero-leakage unsupervised anomaly detection, explainability, and cyber-physical digital twin framework for industrial water treatment and distribution systems.

---

## 1. Three Distinct Operational Pipelines

INDRA-IIoT separates offline testbed benchmarking, synthetic pipeline development, and live closed-loop simulation rather than conflating them into a single execution path:

```mermaid
flowchart TB
    subgraph PipeA["A. Offline SWaT & WaDi.A2 Benchmark Pipeline (Historical SCADA)"]
        A1["SUTD Raw Archives<br/>(SWaT / WaDi)"] -->|convert_raw_to_parquet.py| A2["Processed Parquet<br/>(Normal & Attack)"]
        A2 -->|70/30 Chronological Split| A3["Train Normal (70%)<br/>Zero-Variance Drop + RobustScaler"]
        A3 --> A4["4 Unsupervised Detectors<br/>(IF, DBSCAN, AE, GMM)"]
        A2 -->|Val Normal 30%| A5["Percentile Normalizer &<br/>p99 Threshold Calibration"]
        A4 --> A5
        A5 -->|Post-Hoc Eval| A6["results/swat & results/wadi<br/>(scores.parquet, metrics, baselines)"]
    end

    subgraph PipeB["B. Synthetic Training & Evaluation Pipeline"]
        B1["8-Train Simulator<br/>(src/data/generator/)"] --> B2["50/20/30 Chronological Split<br/>+ TemporalFeatureEngineer"]
        B2 --> B3["src/training/train.py<br/>(IF, DBSCAN, AE, GMM + Ensemble)"]
        B3 --> B4["models/synthetic/ Artifacts<br/>& Synthetic Dashboard Views"]
    end

    subgraph PipeC["C. Live Interactive Simulation & Protocol Stream (Phases 7-8)"]
        C1["Operator Actuation<br/>(Pump, Speed, Valve)"] --> C2["LiveIndustrialSimulator<br/>(Mass-Balance ODEs, 26ch)"]
        C3["FaultInjector<br/>(Physical & Cyber Faults)"] --> C2
        C2 --> C4["OnlineAnomalyDetector<br/>(RobustScaler + IF/AE/GMM + ProcessMonitor)"]
        C5["Local TCP Port 9099 /<br/>JSON Packet Injector"] --> C6["TelemetryIngestionAdapter<br/>(Schema Check & Quarantine)"]
    end

    A6 --> UI["Streamlit SCADA Dashboard (dashboard/app.py)"]
    B4 --> UI
    C4 --> UI
    C6 --> UI
```

---

## 2. Core Architectural Components

### 2.1 Data Ingestion & Validation (`src/data/`)
- **Loaders (`src/data/loaders/`):** Unified `BaseDatasetLoader` abstraction with concrete `SWaTLoader`, `WADILoader`, and `SyntheticLoader`.
- **Synthetic Generator (`src/data/generator/`):** Simulates an 8-train ICS plant across operating regimes (`startup`, `normal`, `low_load`, `medium_load`, `high_load`, `transition`, `shutdown`) with 13 deterministic anomaly types (`anomalies.py`).
- **Schema & Zero-Leakage Guard (`src/data/validation/schema.py`):** Explicitly strips label and metadata columns (`is_anomaly`, `anomaly_type`, `anomaly_id`, `timestamp`, `operating_mode`) via `feature_columns()` and `assert_no_label_leakage()`.
- **Streaming Telemetry Adapter (`src/telemetry/adapter.py`):** Validates JSON payloads (`timestamp`, `source_id`, `signal_name`, finite numeric `value`, `quality` in `{GOOD, BAD, UNCERTAIN}`), enforces monotonic timestamps with an out-of-order quarantine log, maintains a bounded `deque` ring buffer, and includes `LocalSocketTelemetryServer` (`127.0.0.1:9099`). Note: the protocol stream UI currently demonstrates validation, buffering, and rejection auditing independently of the Phase 8 online scorer.

### 2.2 Preprocessing & Feature Engineering (`src/preprocessing/`, `src/features/`)
- **Chronological Splitting (`split_chronological`):** Never shuffles time-series rows.
- **Imputation & Scaling (`src/preprocessing/pipeline.py`):** Forward-fill with training-median fallback (`TimeSeriesImputer`) and `RobustTimeSeriesScaler` (`RobustScaler` fitted strictly on normal training data). Zero-variance and 100%-missing channels are dropped using Train Normal statistics only.
- **Temporal Feature Engineering (`src/features/engineering.py`):** Computes rolling statistics (`[10, 30, 60]`), differences/rates of change, and optional cross-sensor features while recording `FeatureMetadata` mappings from engineered features back to physical sensor tags.

### 2.3 Machine Learning Detectors (`src/models/`)
All models implement `BaseAnomalyDetector` (`fit`, `score_samples`, `save`, `load`):
1. **Isolation Forest (`isolation_forest.py`):** Random feature/split recursive partitioning; shorter average isolation depth yields higher anomaly scores.
2. **DBSCAN (`dbscan.py`):** Optional PCA reduction followed by density clustering; scores test points by distance to nearest core samples.
3. **Deep Autoencoder (`autoencoder.py`):** PyTorch symmetric MLP trained with MSE reconstruction loss on normal data; also provides per-feature reconstruction error for attribution.
4. **Gaussian Mixture Model (`gmm.py`):** Models multi-modal normal density with diagonal covariance and scores negative log-likelihood.
5. **Model Bundle Persistence (`persistence.py`):** `IndustrialModelBundle` serializes scalers, feature manifests, models, normalizers, ensemble weights, and calibrated thresholds for cold-start parity.

### 2.4 Ensemble Scoring, Thresholding & Physical Invariants (`src/ensemble/`, `src/features/process_monitor.py`)
- **Score Normalization (`normalization.py`):** `MultiModelNormalizer` maps heterogeneous detector outputs onto `[0, 1]` using validation normal percentiles (`p1`–`p99`), robust scaling, min-max, or CDF calibration.
- **Ensemble Fusion (`detector.py`):** Supports equal weighting, unsupervised validation-stability weighting (Phase 6B), and temporal run-length persistence filtering (`k` consecutive steps, Phase 6C) to suppress single-sample false alarm spikes.
- **Thresholding (`threshold.py`):** Static empirical percentile thresholds (calibrated at the 99th percentile on Validation Normal) and rolling adaptive percentile thresholds.
- **Process Consistency Monitor (`process_monitor.py`):** Enforces domain physical invariants — pump-status vs. flowmeter coupling (`P_ON` with zero flow or `P_OFF` with high flow), valve position throttling expectations, and tank level rate-of-change bounds — exposing stealthy sensor spoofing where marginal statistics look normal.

### 2.5 Drift Detection & Explainability (`src/drift/`, `src/explainability/`)
- **Drift Monitoring & Shadow Adaptation (`src/drift/detection.py`, `adaptation.py`):** ADWIN / Page-Hinkley / Kolmogorov-Smirnov drift detection. `ShadowAdaptationManager` isolates drift-triggered shadow training, shields against anomalous buffers, requires explicit operator authorization for promotion, and supports rollback (no silent autonomous production retraining).
- **Evidence-Based Explainability (`src/explainability/`):** Computes z-score / robust-IQR deviations against learned normal sensor baselines and multi-model vote agreement (`SWaTExplainer`, `WADIExplainer`, `AnomalyExplainer`), presenting statistical associations rather than claiming proven root causality.
- **Incident Lifecycle (`src/explainability/incident.py`):** `IncidentManager` tracks alerts across `NEW -> ACKNOWLEDGED -> REVIEW -> RESOLVED` in local JSON storage and exports Markdown incident audit reports.

### 2.6 Live Digital Twin Simulation (`src/simulation/`)
```mermaid
sequenceDiagram
    actor Op as Operator / UI
    participant Sim as LiveIndustrialSimulator
    participant Fault as FaultInjector
    participant Det as OnlineAnomalyDetector
    participant UI as Streamlit Simulation View

    Op->>Sim: Toggle Pump / Set Speed / Adjust Valve
    Op->>Fault: Inject Physical or Cyber Fault
    Fault->>Sim: Apply Physical Failures (Pump Trip, Valve Stuck, Leak)
    Sim->>Sim: Step Mass-Balance ODEs (dt=1s, 26 channels)
    Sim->>Fault: Emit True Physical Telemetry
    Fault->>Det: Corrupt Telemetry (Freeze, Bias, Drift, Spike, Spoofing)
    Det->>Det: RobustScaler + IF/AE/GMM + ProcessConsistencyMonitor
    Det-->>UI: Return Scores, Alerts, Violations & Attribution
```

### 2.7 Streamlit Dashboard (`dashboard/`)
- **Entry Point (`dashboard/app.py`):** Five operating modes:
  1. `Interactive Process Simulator` (`dashboard/simulation_view.py`) — live 2-train control & fault injection.
  2. `Real SWaT Benchmark` (`dashboard/swat_views.py` + `src/dashboard/swat_service.py`) — 9 forensic/evaluation modules.
  3. `Real WaDi.A2 Benchmark` (`dashboard/wadi_views.py` + `src/dashboard/wadi_service.py`) — 9 distribution network modules.
  4. `Synthetic Demo` — baseline overview, timeline, event zoom, correlations, model comparison, and placeholder drift/robustness views.
  5. `Telemetry Protocol Stream` — live packet injection, schema rejection log, and quarantine viewer.

---

## 3. Architectural Boundaries & Limitations
- **No Physical Hardware / PLC Connectivity:** All operations run in-process or via local loopback (`127.0.0.1:9099`); no Modbus TCP, OPC UA, PROFINET, or RS-485 fieldbus drivers are implemented.
- **No External Database or REST API:** Uses local Parquet, JSON, Joblib, and PyTorch files rather than SQL/NoSQL databases or FastAPI/Flask microservices.
- **Academic Prototype Scope:** Security and logging workflows draw inspiration from industrial monitoring principles, but INDRA-IIoT is **not** formally certified under IEC 62443, IEC 61508, or ISO 50001 and is intended strictly as an out-of-band research and educational prototype.
