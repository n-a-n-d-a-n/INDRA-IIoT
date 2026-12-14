# INDRA-IIoT: System Architecture & Module Reference Guide
## End-to-End Subsystem Design, Component Responsibilities, Data Flow Tracing, and Repository Module Guide

---

### Executive Overview
This technical reference guide provides an exhaustive specification of the software, machine learning, simulation, and data architecture of INDRA-IIoT. It documents how data, commands, and inference payloads traverse the platform across its three distinct execution pipelines:
- **Pipeline A:** The Historical Industrial Benchmark Pipeline (SWaT & WaDi.A2).
- **Pipeline B:** The Stateful Hydraulic Simulation & Online Detection Pipeline (Phase 8 Digital Twin).
- **Pipeline C:** The Industrial Telemetry Ingestion & Protocol Validation Pipeline.

---

## 1. COMPREHENSIVE ARCHITECTURE & DATA FLOW

### 1.1 Multi-Pipeline Architectural Diagram (Mermaid)

```mermaid
graph TD
    subgraph PIPELINE_A["Pipeline A: Historical Industrial Benchmarks"]
        A_raw["SWaT / WaDi Raw Parquet Data<br/>(449k SWaT rows / 172k WaDi rows)"] --> A_srv["SWaTDataService / WADIDataService<br/>(Downsampling step=15/30, In-Memory Cache)"]
        A_srv --> A_pipe["Pipeline Selector & Temporal Persistence Filter<br/>(Equal / Stability Weighted / Window k=1..15)"]
        A_pipe --> A_exp["SWaTExplainer / WADIExplainer<br/>(Root-Cause Attribution & Sensor Baselines)"]
        A_pipe --> A_inc["IncidentManager<br/>(Lifecycle: NEW -> ACK -> RESOLVED)"]
        A_pipe --> A_ui["Streamlit Benchmark Views<br/>(Timeline, Replay, Scenario Explorer)"]
    end

    subgraph PIPELINE_B["Pipeline B: Stateful Simulation & Online Detection"]
        B_sim["LiveIndustrialSimulator<br/>(Hydraulic Solver: Mass Balance, Inertia)"]
        B_inj["FaultInjector<br/>(Physical Trip / Leak / Sensor Spoofing)"]
        B_act["Operator Controls<br/>(Pump Speed [0..1], Valve Opening [0..100%])"]

        B_act --> B_sim
        B_inj -->|Physical Faults| B_sim
        B_sim -->|True Physical Telemetry| B_inj
        B_inj -->|Corrupted Telemetry Vector| B_det["OnlineAnomalyDetector<br/>(RobustScaler, Multi-Model, Invariants)"]
        B_det --> B_res["OnlineDetectionResult<br/>(Norm Scores, Alert Reasons, Z-Scores)"]
        B_res --> B_ui["Streamlit Simulation View<br/>(3-Panel SCADA Strip Charts & Diagnostic Banner)"]
    end

    subgraph PIPELINE_C["Pipeline C: Telemetry Protocol Ingestion & Drift"]
        C_pkt["Industrial Telemetry Packets<br/>(JSON / Modbus-like frames)"] --> C_adp["TelemetryAdapter<br/>(Schema Validation, Out-of-Order Tracking)"]
        C_adp --> C_buf["Sliding Packet Buffer<br/>(Ring Buffer size=1000)"]
        C_buf --> C_dft["DriftDetector<br/>(Two-Sample KS-Test, ADWIN)"]
        C_buf --> C_ui["Streamlit Telemetry Stream View<br/>(Buffer Health, Ingestion Latency, Drift Status)"]
    end
```

---

## 2. DETAILED PIPELINE DISTINCTIONS

It is critical to distinguish the three operational pipelines implemented in the codebase:

| Architectural Dimension | Pipeline A: Historical Benchmarks | Pipeline B: Live Stateful Simulation | Pipeline C: Telemetry Ingestion |
| :--- | :--- | :--- | :--- |
| **Data Ingestion Source** | Pre-recorded SCADA Parquet datasets | In-process numerical differential solver | Streaming JSON packet frames |
| **Primary Execution Code** | `src/dashboard/swat_service.py`<br/>`src/dashboard/wadi_service.py` | `src/simulation/live_simulator.py`<br/>`src/simulation/online_detector.py` | `src/telemetry/adapter.py`<br/>`src/streaming/replay.py` |
| **Temporal Dynamic** | Static historical timeline (Dec 2015 / Oct 2017) | Live running clock ($dt = 1.0\text{s}$) | Asynchronous incoming packet stream |
| **Model Inference Mode** | Offline batch-computed scores (`scores.parquet`) | Single-step streaming inference | Buffer validation & sliding window |
| **Operator Intervention** | Non-intrusive (zoom, filter, downsample) | Full physical actuation & fault injection | Packet injection and drop simulation |
| **Active Streamlit View** | `dashboard/swat_views.py`<br/>`dashboard/wadi_views.py` | `dashboard/simulation_view.py` | `dashboard/app.py` (`Telemetry Protocol Stream`) |

---

## 3. FOLDER-BY-FOLDER & MODULE-BY-MODULE REFERENCE

### 3.1 `src/simulation/` — Stateful Digital Twin Subsystem
- **`live_simulator.py`:**
  - `TrainPhysicalState`: Dataclass encapsulating underlying fluid states: `tank_level`, `pump_state`, `pump_speed`, `pump_target_speed`, `valve_pos`, `valve_target_pos`, `flow_1`, `pressure_1`, `flow_2`, `pressure_2`, `dosing_conc`, and mechanical failure flags.
  - `LiveIndustrialSimulator`: Deterministic simulation engine.
    - `__init__(n_trains=2, seed=42, ambient_noise_std=0.02, enable_noise=True)`: Initializes physical trains and PRNG state.
    - `step(dt=1.0) -> Dict[str, float]`: Solves mass-balance differential equations, applies pump acceleration time constant ($\tau=2.0\text{s}$), calculates valve pressure drops, updates chemical dosing, and returns the 26-channel observation vector.
    - `reset(seed=None)`: Restores tanks to $55.0\%$, pumps to speed $0.55$, and valves to $65.0\%$.
    - `set_pump_speed(speed, train_idx=0)`: Sets target mechanical speed $[0.0, 1.0]$.
    - `toggle_pump(train_idx=0)`: Commands electrical power ON/OFF.
    - `set_valve_position(pos, train_idx=0)`: Sets valve opening $[0.0, 100.0\%]$.
    - `get_state() -> Dict[str, Any]`: Returns complete true physical ground truth.
- **`faults.py`:**
  - `FaultCategory`: Enum (`PHYSICAL`, `OBSERVATION`).
  - `FaultType`: Enum (`PUMP_TRIP`, `VALVE_STUCK`, `PIPE_LEAK`, `SENSOR_STUCK`, `SENSOR_BIAS`, `SENSOR_DRIFT`, `SENSOR_SPIKE`, `FLOW_METER_SPOOFING`).
  - `InjectedFault`: Dataclass tracking active fault metadata, start time, and duration.
  - `FaultInjector`: Central fault management engine.
    - `inject_fault(fault_type, target, params, duration_s, current_sim_time) -> str`: Registers and activates a new fault ID.
    - `apply_physical_faults(sim)`: Modifies physical simulator internals (e.g., sets `pump_mechanical_failed=True`).
    - `corrupt_telemetry(raw_telemetry, current_sim_time) -> Dict[str, float]`: Intercepts and modifies observation signals (e.g., spoofs `FIT_101` to $24.5\,\text{m}^3/\text{h}$ while pump is stopped).
    - `clear_all_faults(sim, current_sim_time)`: Restores physical states and cleans observation layers without state corruption.
- **`online_detector.py`:**
  - `OnlineDetectionResult`: Encapsulates step number, sim time, raw/norm scores, model alerts, consistency violations, overall alert boolean, alert reasons, and top contributing sensor z-scores.
  - `OnlineAnomalyDetector`: Single-step streaming inference adapter.
    - `fit_baseline(n_baseline_samples=250)`: Generates normal operating trajectory, fits `RobustScaler`, fits baseline `IsolationForest`, `Autoencoder`, and `GMM`, calibrates score normalization percentiles, and sets calibrated alarm thresholds.
    - `score_observation(telemetry, sim_time) -> OnlineDetectionResult`: Scales input vector, computes model scores, evaluates `ProcessConsistencyMonitor` rules, calculates robust sensor deviations, and emits unified decision.

---

### 3.2 `src/features/` & `src/explainability/` — Physical Invariants & Diagnostics
- **`src/features/process_monitor.py`:**
  - `ConsistencyViolation`: Dataclass recording timestamp, rule ID, primary sensor, actuator, observed values, expected range, deviation, severity, and plain-English explanation.
  - `ProcessConsistencyMonitor`: Enforces physical invariant relationships learned strictly from Train Normal data:
    - `fit_from_normal(df_train_normal)`: Learns empirical pump-status bounds for flow, valve-status bounds for pressure, and maximum normal tank level rate-of-change ($\Delta L / \Delta t$).
    - `evaluate_sample(row, prev_row) -> List[ConsistencyViolation]`: Evaluates current sample for physical contradictions (e.g., pump running for $>3\text{s}$ with flow $<0.5\,\text{m}^3/\text{h}$).
- **`src/explainability/swat_explainer.py` & `wadi_explainer.py`:**
  - `SWaTExplainer`: Loads baseline sensor medians and IQRs.
  - `explain_anomaly(sample, top_k=5) -> Dict[str, Any]`: Computes robust standardized deviations ($z = |x_j - \text{median}_j| / (\text{IQR}_j / 1.349)$) and maps them to subsystem names.
- **`src/explainability/incident.py`:**
  - `Incident`: Dataclass tracking incident ID, timestamp, pipeline, score, severity, status (`NEW`, `ACKNOWLEDGED`, `UNDER_INVESTIGATION`, `RESOLVED`), operator notes, and contributing sensors.
  - `IncidentManager`: Manages incident creation, state transitions, and JSON persistence.

---

### 3.3 `src/models/` & `src/ensemble/` — Machine Learning Estimators
- **`src/models/base.py`:** Abstract base class defining `fit(X)`, `predict_score(X)`, and `save/load` protocols.
- **`src/models/isolation_forest.py`:** Implements `IsolationForestDetector` wrapping scikit-learn with score inversion ($s \in [0, 1]$).
- **`src/models/autoencoder.py`:** Implements `AutoencoderDetector` in PyTorch with symmetric encoder-decoder, Adam optimization, and MSE reconstruction scoring.
- **`src/models/gmm.py`:** Implements `GMMDetector` wrapping scikit-learn `GaussianMixture` with diagonal covariance.
- **`src/models/dbscan.py`:** Implements `DBSCANDetector` with ball-tree spatial indexing and noise classification.
- **`src/models/persistence.py`:** Implements `ModelBundle` for comprehensive `.joblib` serialization, including preprocessing transformers, models, feature manifests, and metadata.
- **`src/ensemble/normalization.py`:** Implements `MultiModelNormalizer` performing empirical percentile clipping ($P_1$ to $P_{99}$) on validation telemetry.
- **`src/ensemble/weighted.py`:** Computes inverse-variance stability weights across models.

---

### 3.4 `src/dashboard/` & `dashboard/` — SCADA Web Console
- **`src/dashboard/swat_service.py` & `wadi_service.py`:** High-performance data access layer using `@st.cache_resource`. Downsamples 449k rows into 15,000 plotting points for sub-50ms Streamlit chart rendering.
- **`dashboard/app.py`:** Main entrypoint, sidebar routing, theme definitions, and newcomer guide.
- **`dashboard/simulation_view.py`:** Live SCADA console containing the 3-step Quick-Start Guide, plain-English glossary, actuator controls, fault injection dropdown, and 3-panel synchronized Plotly strip charts.
- **`dashboard/swat_views.py` & `wadi_views.py`:** Detailed multi-tab exploratory pages including system overviews, anomaly timelines, attack replays, and incident management tables.

---

## 4. SYSTEM CONFIGURATION & REPRODUCIBILITY SPECS

Configurations are managed via structured YAML files located in `configs/`:
- **`configs/default.yaml`:**
  - Global random seeds (`42`).
  - Preprocessing parameters (RobustScaler, zero-variance threshold = $0.0$).
  - Logging levels and evaluation metrics specs.
- **`configs/swat.yaml`:**
  - Active channel list ($40$ channels).
  - Validation split ratio ($0.30$).
  - Target False Positive Rate ($0.01$).
  - Subsystem mapping ($P1$ through $P6$).
- **`configs/wadi.yaml`:**
  - Active channel list ($93$ channels).
  - Multi-stage network topology mappings.
  - Drop channel list ($4$ uninstrumented + $30$ constant).
- **`configs/synthetic.yaml`:**
  - Simulation timestep ($dt = 1.0\text{s}$).
  - Train duration ($48\text{h}$) and anomaly injection schedules.

---

## 5. ERROR HANDLING, NUMERICAL SAFEGUARDS & EDGE CASES

The codebase implements comprehensive numerical and runtime safeguards:
1. **Division by Zero Protection:**
   All normalization, scaling, and variance formulas include an explicit epsilon parameter ($\epsilon = 1 \times 10^{-6}$ or $1 \times 10^{-8}$).
2. **Hydraulic Numerical Clamping:**
   Tank levels in `LiveIndustrialSimulator` are strictly clamped to $[0.0, 100.0\%]$ via saturation limits to prevent unphysical negative fluid volumes.
3. **Invalid Actuator State Handling:**
   `ProcessConsistencyMonitor` safely parses non-numeric or unmapped actuator states, logging structured validation warnings without raising uncaught exceptions.
4. **Graceful Sensor Degradation:**
   Online inference automatically detects missing or `NaN` channels in incoming telemetry frames, falling back to learned normal baseline medians while issuing diagnostic warnings.

---
*Module reference verified directly against repository source files and unit test definitions.*
