# INDRA-IIoT — Critical Interactivity and Simulation Reality Audit

**Document Version:** 1.0.0  
**Date:** 2026-10-17  
**Author:** Antigravity AI Engineering & Audit Team  
**Scope:** Complete Code-Level Audit of Simulation, Real-Time Interactivity, and Streaming Inference Capabilities  

---

## 1. Executive Summary

A comprehensive code-level inspection was conducted across all four operational modes in the INDRA-IIoT platform (`dashboard/app.py`, `dashboard/swat_views.py`, `dashboard/wadi_views.py`, `src/telemetry/adapter.py`, `src/data/generator/process_simulator.py`, and `src/models/persistence.py`).

### Key Finding
**The user's critique is 100% correct.** Despite earlier milestone reports documenting completion of Phase 5, Phase 6, and Phase 7, the INDRA-IIoT dashboard currently operates almost entirely as a **retrospective forensic visualization tool and static benchmark dashboard**.

1. **No Live Process Simulation in the UI:** There is currently no continuously running, interactive industrial process simulator connected to the user interface. Time does not advance dynamically in any mode.
2. **Synthetic Demo is Frozen Mid-Semester Baseline:** The "🧪 Synthetic Demo" mode merely loads a precomputed batch parquet file (`data/raw/synthetic/synthetic_dataset.parquet`) generated offline at project inception. The UI contains literal placeholder text for anomaly score timelines and explanations (`dashboard/app.py:611-613`, `dashboard/app.py:689-706`).
3. **Telemetry Stream is Buffer-Only without Detector:** The "⚡ Telemetry Protocol Stream" mode validates JSON schema and buffers packets in a bounded deque (`src/telemetry/adapter.py`). It **does not execute any anomaly detection inference** on incoming packets; no models are invoked, no scores are computed, and no dynamic alerts are generated.
4. **Overall Verdict:** **Category B: Historical replay with limited interactive controls and precomputed forensic dashboards.**

---

## 2. Code Evidence for Each Existing Mode

### Mode 1: Real SWaT Benchmark
* **Entrypoint & Routing:** `dashboard/app.py:169-219` routes to `dashboard/swat_views.py` using `SWaTDataService` (`src/dashboard/swat_service.py:27`).
* **Data Sources:** Precomputed parquet `results/swat/scores.parquet` (449,919 rows) and scenario evaluation CSV `results/swat/scenario_eval.csv` (31 cataloged attacks).
* **Execution Path:**
  - Macro timeline: `SWaTDataService.load_downsampled_scores(step=30)` reads precomputed scores from disk.
  - Attack Replay: `SWaTDataService.get_replay_data(attack_id)` slices the pre-existing dataframe using historical timestamps `[t_onset - pre_buffer, t_end + post_buffer]`.
  - Process Consistency: Slices historical sensor columns (`FIT101`, `P101`, `P102`) for Attack #2.
* **Capabilities Verified:**
  - Precomputed / Static results: **YES** (All 449,919 rows and model scores were generated offline).
  - Historical dataset replay: **YES** (Slices existing arrays based on dropdown selection).
  - Continuously changing simulated values: **NO** (Zero dynamic state changes).
  - User-controlled process operation: **NO** (No control buttons or setpoints for pumps, valves, or dosing).
  - User-triggered faults/attacks: **NO** (Can only select historical attacks that occurred in 2015).
  - Real-time model inference: **NO** (Models are not loaded; scores are read from parquet).
  - Dynamic alerts/incident creation: **PARTIAL** (Operator can click "Create Incident" in `render_swat_incidents()`, which appends metadata to `results/swat/incidents.json`).
  - Feedback loop: **NO**.

### Mode 2: Real WaDi.A2 Benchmark
* **Entrypoint & Routing:** `dashboard/app.py:220-270` routes to `dashboard/wadi_views.py` using `WADIDataService` (`src/dashboard/wadi_service.py:27`).
* **Data Sources:** Precomputed parquet `results/wadi/scores.parquet` (172,801 rows) and `results/wadi/scenario_eval.csv` (14 cataloged attacks).
* **Execution Path:** Identical architecture to SWaT; downsamples or slices precomputed parquet arrays.
* **Capabilities Verified:**
  - Static / precomputed results: **YES**.
  - Historical dataset replay: **YES**.
  - Continuously changing simulated values: **NO**.
  - User-controlled process operation: **NO**.
  - User-triggered faults/attacks: **NO**.
  - Real-time model inference: **NO**.
  - Dynamic alerts/incidents: **PARTIAL** (Form-based file write to `results/wadi/incidents.json`).
  - Feedback loop: **NO**.

### Mode 3: Synthetic Demo
* **Entrypoint & Routing:** `dashboard/app.py:282-332` calls `load_data()` (`pd.read_parquet("data/raw/synthetic/synthetic_dataset.parquet")`) and `load_evaluation_results()` (`reports/evaluation_results.json`).
* **Execution Path:**
  - `render_overview_page(df, events, eval_results)` (`dashboard/app.py:462`): Displays static summary metrics and Plotly charts for the batch dataset.
  - `render_timeline_page(df, events)` (`dashboard/app.py:543`): User adjusts `st.slider("Start Sample")` and `st.slider("Window Size")` to pan across the static dataframe. Lines 611–613 explicitly state:
    ```python
    st.subheader("Anomaly Score Timeline (Placeholder)")
    st.info("Run model inference to generate anomaly scores for this timeline.")
    ```
  - `render_investigation_page(df, events)` (`dashboard/app.py:626`): Displays sensor context around pre-labeled events in `anomaly_events.csv`. Lines 689–706 display a hardcoded text string titled `"AI Explanation (Placeholder)"`.
  - `render_drift_page()` (`dashboard/app.py:828`): Displays a static hardcoded Pandas DataFrame of mock drift events.
  - `render_robustness_page()` (`dashboard/app.py:844`): Displays a static hardcoded Pandas DataFrame of perturbation experiments.
* **Capabilities Verified:**
  - Continuously changing simulated values: **NO**.
  - User-controlled process operation: **NO**.
  - User-triggered faults/attacks: **NO**.
  - Real-time model inference: **NO**.
  - Dynamic alerts/incidents: **NO**.
  - Feedback loop: **NO**.

### Mode 4: Telemetry Protocol Stream
* **Entrypoint & Routing:** `dashboard/app.py:271-280`, `render_telemetry_stream_page()` (`dashboard/app.py:335-460`).
* **Underlying Engine:** `src/telemetry/adapter.py:TelemetryIngestionAdapter`.
* **Execution Path:**
  - User clicks "Inject Valid SWaT Telemetry" (`dashboard/app.py:381`), "Inject Valid WaDi Telemetry" (`dashboard/app.py:394`), "Inject Malformed Packet" (`dashboard/app.py:408`), or "Inject Out-of-Order Packet" (`dashboard/app.py:418`).
  - `adapter.ingest(payload)` runs `validate_payload()` checking types (`float`, `timestamp > 0`, `quality in GOOD/BAD/UNCERTAIN`) and monotonicity (`timestamp >= last_timestamp`).
  - If valid, the packet is pushed to `adapter.buffer: collections.deque(maxlen=500)`.
  - If invalid or out-of-order, it is pushed to `adapter.rejection_log` or `adapter.quarantine_log`.
  - The UI updates `st.metric` cards and displays `adapter.to_dataframe().tail(15)`.
* **Missing Execution Link:**
  - **Zero model scoring:** Ingested packets are **never** passed to `score_samples()` or any model bundle.
  - **Zero anomaly evaluation:** No scores, thresholds, or alarms are updated.
  - **Packet injection is manual or external TCP socket:** There is no continuous simulation generator feeding this adapter.
* **Capabilities Verified:**
  - Schema validation & type checking: **YES** (`src/telemetry/adapter.py:102-145`).
  - Out-of-order quarantine: **YES** (`src/telemetry/adapter.py:172-180`).
  - Bounded buffering: **YES** (`collections.deque(maxlen=500)`).
  - End-to-end real-time anomaly detection: **ABSENT**.

---

## 3. Capability Matrix

| Feature | Present in Code? | Interactive in Running UI? | Uses New/Incoming Observations? | Runs Live Anomaly Inference? | Evidence (File & Functions) | Missing Pieces |
|---|---|---|---|---|---|---|
| **Physics-Based Differential Equations** | IMPLEMENTED | ABSENT | ABSENT | ABSENT | `src/data/generator/process_simulator.py:ProcessSimulator._step_train()` | Decoupled from runtime; only called by offline batch CLI (`generate.py`). |
| **Interactive Process Actuation (Pumps/Valves)** | ABSENT | ABSENT | ABSENT | ABSENT | None (No UI controls or setter methods) | State machine with operator setpoint controls in UI. |
| **Simulation Clock (Start/Pause/Step/Reset)** | ABSENT | ABSENT | ABSENT | ABSENT | None | In-memory session state clock and step loop. |
| **On-Demand Fault & Attack Injection** | PARTIAL | ABSENT | ABSENT | ABSENT | `src/data/generator/anomalies.py:AnomalyInjector` | Injector only runs on full DataFrames during batch generation. No per-step live injection API. |
| **Real-Time Telemetry Streaming Ingestion** | IMPLEMENTED | PARTIAL | IMPLEMENTED | ABSENT | `src/telemetry/adapter.py:TelemetryIngestionAdapter.ingest()` | Manual button clicks or external TCP client; no automatic continuous feed. |
| **Online Model Inference on New Readings** | IMPLEMENTED | ABSENT | ABSENT | ABSENT | `src/models/persistence.py:IndustrialModelBundle.score_samples()` | Not wired to UI or telemetry stream; only used in unit tests. |
| **Real-Time Dynamic Anomaly Scores & Alarms** | ABSENT | ABSENT | ABSENT | ABSENT | `dashboard/app.py:611-613` (placeholder text) | Real-time score buffer and alarm triggering logic. |
| **Dynamic Sensor Explainability on Live Data** | ABSENT | ABSENT | ABSENT | ABSENT | `dashboard/app.py:689-706` (placeholder text) | Live z-score/contribution calculation on new observations. |
| **Process Consistency Rule Checking Live** | PARTIAL | PARTIAL | ABSENT | ABSENT | `dashboard/wadi_views.py:render_wadi_replay()` (Attack #2 static check) | Rule engine evaluates static historical dataframe; not connected to live observations. |
| **Historical Forensic Attack Replay** | IMPLEMENTED | IMPLEMENTED | ABSENT (Historical) | ABSENT (Precomputed) | `dashboard/swat_views.py:render_swat_replay()` | N/A (Fully functional for historical forensic analysis). |

### Overall Verdict

> **VERDICT: B — Historical replay with limited interactive controls and precomputed forensic dashboards.**  
>
> INDRA-IIoT is an advanced, well-documented historical forensic benchmark platform for SWaT and WaDi.A2 with rigorous reproducibility, but it is **not yet an interactive process simulator** nor an **end-to-end streaming anomaly detection system**.

---

## 4. Existing Synthetic Demo Assessment (Relative to Mid-Sem)

Tracing the complete execution flow of the Synthetic Demo answers the 9 specific investigation questions:

### 1. Does it generate new sensor observations as the simulation runs, or does it only load a previously generated dataset?
**Answer: It only loads a previously generated dataset.**  
*Evidence:* `dashboard/app.py:126-136` defines `load_data()`, which executes `pd.read_parquet("data/raw/synthetic/synthetic_dataset.parquet")`. When the page renders, it displays slices of this static file. No generator function is called.

### 2. Does time advance during the user's interaction?
**Answer: No.**  
*Evidence:* Timestamps in the Synthetic Demo are fixed historical timestamps generated in January 2026. The dashboard renders static charts; there is no auto-refresh, simulation clock, or time-step increment.

### 3. Can the user start, pause, resume, reset, or step through the process?
**Answer: No.**  
*Evidence:* Inspection of `dashboard/app.py:462-863` reveals only two interactive controls: `st.slider("Start Sample")` and `st.slider("Window Size")` (`dashboard/app.py:554-556`). These controls adjust the `iloc` index of the static DataFrame. There are no start, pause, resume, reset, or step controls.

### 4. Can the user control pumps, valves, flow rates, tank levels, pressure, or other process variables?
**Answer: No.**  
*Evidence:* There are zero UI input widgets (`st.button`, `st.slider`, `st.toggle`) mapped to process actuators (`P_101`, `P_101_SPD`, `MV_101`). In `src/data/generator/process_simulator.py:221-250`, actuator values are driven strictly by a predefined regime schedule (`RegimeSchedule`) compiled into the batch file.

### 5. Can the user inject faults or attacks while the process is running?
**Answer: No.**  
*Evidence:* Anomaly injection is implemented in `src/data/generator/anomalies.py:AnomalyInjector.inject()`. This method takes an entire Pandas DataFrame, selects random slices across historical indices, corrupts the columns, and returns a new DataFrame. There is no interactive injection interface in the running UI.

### 6. Do those interventions actually change the generated sensor readings?
**Answer: N/A (Interventions cannot be made in the UI).**  
*Evidence:* In the batch generator, `AnomalyInjector` modifies values in the static file. However, in the dashboard, the user can only view previously injected anomalies recorded in `anomaly_events.csv`.

### 7. Are newly generated readings passed through fitted anomaly detection models?
**Answer: No.**  
*Evidence:* `dashboard/app.py:611-613` contains the exact code:
```python
st.subheader("Anomaly Score Timeline (Placeholder)")
st.info("Run model inference to generate anomaly scores for this timeline.")
```
Fitted models stored in `models/synthetic/` (`isolation_forest`, `autoencoder`, `gmm`, `dbscan`) are never loaded or executed by `dashboard/app.py`.

### 8. Do anomaly scores, thresholds, alarms, and incident states update because of those new readings?
**Answer: No.**  
*Evidence:* Because no new readings are generated and no models are scored, scores and alarms are static.

### 9. Is the Synthetic Demo merely the old mid-semester implementation, with newer features limited to result visualization?
**Answer: Yes, exactly.**  
*Evidence:* The entire synthetic pipeline in `dashboard/app.py` lines 462–863 is identical to the Phase 1 mid-semester prototype. The recent Phase 5/6/7 work focused on SWaT/WaDi benchmark reproducibility, model bundles, temporal filters, and protocol ingestion, leaving the Synthetic Demo page untouched.

---

## 5. Telemetry Protocol Stream Mode Assessment

Inspection of `src/telemetry/adapter.py` and `dashboard/app.py:335-460` demonstrates:

1. **Packet Injection is Manual:** Telemetry packets only enter the system when a user manually clicks an injection button (`Inject Valid SWaT Telemetry`, `Inject Valid WaDi Telemetry`, etc.) or when an external TCP client connects to port 9099. There is no background simulation process generating continuous telemetry.
2. **No Active Anomaly Detection Pipeline:** Ingested packets are validated for types, checked for timestamp ordering, and appended to `collections.deque(maxlen=500)`. They are **never** passed to an active detector (`IndustrialModelBundle.score_samples()`, `IsolationForestDetector`, etc.).
3. **No Dynamic Alarms or Incidents:** The dashboard only displays buffer counts (`Total Ingested`, `Buffered Valid`, `Rejected Malformed`, `Quarantined Out-of-Order`) and raw table previews (`df_buf.tail(15)`). It does not compute anomaly scores or trigger incident alerts.
4. **Summary Statement:** The Telemetry Protocol Stream mode is an **isolated network ingestion and schema validation demonstrator**. It proves the platform can enforce schemas and handle TCP streams safely without connecting to live PLCs, but it is **not** an end-to-end real-time anomaly detection pipeline.

---

## 6. Why the Website Feels Like Results Rather Than a Simulation

The platform creates the impression of an academic paper or static dashboard rather than an active industrial control simulation for four architectural reasons:

1. **Parquet-Centric Data Flow:** Every benchmark module reads from precomputed static Parquet files (`results/swat/scores.parquet`, `results/wadi/scores.parquet`, `data/raw/synthetic/synthetic_dataset.parquet`). Slicing a static file creates a read-only reporting experience.
2. **Absence of a Stateful In-Memory Process Loop:** Industrial simulators maintain state (`level[t] = level[t-1] + dt * (inflow - outflow)`). Streamlit reruns scripts from top to bottom on every user click; without storing state in `st.session_state` or a persistent background worker, the process cannot advance.
3. **Decoupled Model Inference:** Detection models were trained offline and evaluated in batch scripts (`src/evaluation/run_experiment.py`, `src/swat/train_swat.py`). Their predictions were saved to disk. The web app was designed to display those saved metrics rather than run the models on demand.
4. **Read-Only Operator Persona:** In real industrial SCADA/HMI systems (Wonderware, WinCC, Ignition), the operator toggles pumps, adjusts valves, and acknowledges active alarms. In INDRA-IIoT, the user is cast as a forensic auditor reviewing past attacks.

---

## 7. Recommended Architecture & Implementation Plan

To transform INDRA-IIoT into a demonstrably interactive, real-time simulation without compromising existing benchmark integrity or breaking passing tests, we propose a modular 4-layer architecture.

### Architectural Blueprint

```
+-------------------------------------------------------------------------------+
|                             Streamlit Dashboard UI                            |
|  - Simulation Clock & Speed Controls (Start / Pause / Step / Reset / Tick)    |
|  - Operator Control Panel (P101 State, Pump Speed Slider, MV101 Valve Slider) |
|  - Fault Injection Console (Sensor Stuck, Bias Drift, Spikes, Pump Tripping)  |
|  - Real-Time SCADA Gauges & Strip Charts (Telemetry, Scores, Thresholds)      |
|  - Live Alarm Banner & Dynamic Incident Trigger                               |
+-------------------------------------------------------------------------------+
                                      |   ^
                    Operator Controls |   | Telemetry & Alert State
                                      v   |
+-------------------------------------------------------------------------------+
|                      Live Process Simulation Engine                           |
|  - Class: LiveIndustrialSimulator (Stateful step(dt) loop)                    |
|  - Physics Model: 2-Train Water Treatment (Tank Levels, Pumps, Valves, Flow)  |
|  - Fault Injection Engine: Live sensor corruption & physical fault triggers   |
|  - State Persistence: Stored in st.session_state                              |
+-------------------------------------------------------------------------------+
                                      |
                     Per-Step Vector [x_1, x_2, ..., x_26]
                                      v
+-------------------------------------------------------------------------------+
|                       Online Detection & Scoring Adapter                      |
|  - Component: IndustrialModelBundle / OnlineScoringPipeline                   |
|  - Preprocessing: RobustScaler.transform()                                    |
|  - Inference: Isolation Forest, Autoencoder, DBSCAN, GMM, Ensemble            |
|  - Normalization: MultiModelNormalizer                                        |
|  - Rule Check: Process Consistency Monitor (e.g. Pump ON but Flow == 0)       |
|  - Output: Per-timestep scores, threshold exceedances, contributing sensors   |
+-------------------------------------------------------------------------------+
                                      |
                     Real-Time Detection Results [Scores, Flags]
                                      v
+-------------------------------------------------------------------------------+
|                       Dynamic Incident & Alert Lifecycle                      |
|  - Rolling 100-sample circular telemetry & score buffer                       |
|  - Temporal Persistence Filter (k consecutive breaches -> Alarm)             |
|  - Live Incident State (NORMAL -> INVESTIGATING -> ACTIVE ALARM)              |
+-------------------------------------------------------------------------------+
```

### Proposed Implementation Phases

#### Phase 8A: Stateful Process Simulator & Operator Controls
1. Create `src/simulation/live_simulator.py`:
   - Refactor `src/data/generator/process_simulator.py` into a stateful, per-step simulator (`LiveProcessSimulator`).
   - Maintain physical state: `tank_level`, `pump_speed`, `pump_state`, `valve_pos`, `flow_1`, `flow_2`, `pressure_1`, `pressure_2`, `temp`, `quality`.
   - Implement `step(dt: float)` method executing differential mass and momentum balance equations.
   - Implement operator actuation setters: `set_pump_speed(speed: float)`, `set_valve_position(pos: float)`, `toggle_pump(state: bool)`.
   - Fully reproducible when seeded.

#### Phase 8B: Real-Time Fault and Attack Injection Engine
1. Integrate interactive fault injection into `LiveProcessSimulator`:
   - **Physical Faults:**
     - Pump Mechanical Failure (sets pump speed to 0 despite control signal).
     - Valve Stuck (freezes valve position at specified percentage).
     - Pipe Leakage (drops flow rate and downstream pressure).
   - **Cyber-Physical / Telemetry Spoofing:**
     - Sensor Stuck at constant value (e.g. `LIT_101 = 55.0%` while draining).
     - Sensor Bias / Calibration Drift (linear drift offset $+ \Delta$).
     - Pulse / Noise Spikes (random gaussian burst).
     - Flow Spoofing (reports normal flow while pump is stopped).
2. Distinguish clearly between physical faults (which propagate through the fluid dynamics) and sensor manipulation (which only corrupts the reported telemetry).

#### Phase 8C: Real-Time Online Inference Adapter
1. Build `src/simulation/online_detector.py`:
   - Load pre-trained models from `models/synthetic/` (Isolation Forest, Autoencoder, GMM, Preprocessing Scaler).
   - Implement single-step scoring: `score_observation(obs_dict) -> Dict[str, float]`.
   - Pass observation through scaler -> detectors -> normalizer -> ensemble.
   - Evaluate against calibrated thresholds (`threshold_strategy.joblib`).
   - Run Process Consistency Monitor rules (e.g., `P_101 == 1` and `FIT_101 < 0.5` triggers consistency violation).

#### Phase 8D: Interactive Dashboard Overhaul ("Interactive Simulation" View)
1. Add an interactive control console to the Synthetic / Simulation mode:
   - Play / Pause / Step / Reset buttons with continuous auto-advance capability.
   - Actuator control sliders (Pump 101 Speed, Valve 101 Position).
   - Fault injection dropdown and toggle buttons (Inject Fault -> Observe -> Clear Fault).
   - Real-time strip charts:
     - Top: Live Physical Readings (`LIT_101`, `FIT_101`, `PIT_101`).
     - Middle: Live Anomaly Scores (Isolation Forest, Autoencoder, Ensemble) with calibrated threshold line.
     - Bottom: Process Consistency & Alarm Status banner.
   - Visual feedback loop: Injecting a fault immediately causes anomaly scores to spike and alarms to trigger; clearing the fault restores nominal scores.

---

## 8. Files Likely to Require Changes

| File Path | Action | Description |
|---|---|---|
| `src/simulation/live_simulator.py` | **NEW** | Stateful physical process simulator with step-by-step update and actuator setters. |
| `src/simulation/faults.py` | **NEW** | Live fault injection manager (stuck sensor, drift, pump failure, valve stuck). |
| `src/simulation/online_detector.py` | **NEW** | Adapter wrapping `models/synthetic/` bundle for single-step online inference. |
| `dashboard/simulation_view.py` | **NEW** | Streamlit UI module for the interactive control panel, strip charts, and alarm banner. |
| `dashboard/app.py` | **UPDATE** | Wire `simulation_view.py` into the main application under an explicit "Interactive Process Simulator" tab. |
| `tests/test_live_simulation.py` | **NEW** | Unit tests for state transitions, conservation laws, actuator responses, and fault injection. |
| `tests/test_online_detector.py` | **NEW** | Unit tests verifying per-step scoring against fitted baseline models. |

---

## 9. Test Plan & Measurable Acceptance Criteria

1. **State Continuity Test:**
   - Stepping the simulator 10 times with constant inputs produces continuous, non-zero, bounded physical trajectories.
2. **Actuator Response Test:**
   - Setting `pump_speed = 0` causes `flow_1` to drop to zero within physical time constant $\tau = 120\text{s}$.
   - Closing `valve_pos = 0` causes `flow_2` to reach 0 and increases upstream `pressure_1`.
3. **Fault Injection & Clearing Test:**
   - Injecting `SENSOR_STUCK` on `FIT_101` locks the value. Anomaly score increases above threshold ($> 0.50$) within 5 steps.
   - Clearing the fault returns `FIT_101` to dynamic tracking. Anomaly score returns below threshold within 5 steps.
4. **Latency Budget Test:**
   - Per-step physical simulation + 4-model inference takes $< 25\text{ms}$ per observation, comfortably supporting real-time user interaction.
5. **Zero Regression Guarantee:**
   - Existing 101/101 test suite passes without failure.
   - `scripts/verify_benchmark_integrity.py` passes with zero discrepancies against SWaT/WaDi frozen baselines.

---

## 10. Risks and Limitations

1. **Streamlit Execution Model Constraints:**
   - Streamlit re-executes the script on each interaction. Live animation requires maintaining state in `st.session_state` and running a controlled stepping loop or step-by-step trigger to avoid blocking browser responsiveness.
2. **Online Inference Performance:**
   - Running full neural network autoencoders sample-by-sample can induce overhead if PyTorch tensor conversion is unoptimized. Using lightweight inference or batching 5–10 steps amortizes conversion costs.
3. **Model Domain Specificity:**
   - Pre-trained synthetic models in `models/synthetic/` expect the 26-channel synthetic schema. They cannot be directly fed SWaT (40 channels) or WaDi (93 channels) telemetry without schema adaptation. The interactive simulation should operate on the 2-train synthetic water treatment schema.
4. **Industrial Disclaimer:**
   - The simulation is a mathematical representation of industrial hydraulics and control loops. It does not replace hardware-in-the-loop (HIL) PLC testing and must continue to display the authenticated source origin badge.

---

## Direct Answers to Audit Questions

### 1. Is there currently a real interactive industrial process simulator?
**No.** The repository contains equations for simulating a process in `src/data/generator/process_simulator.py`, but it was only executed as an offline batch generator to create a static parquet file. The running UI does not have an active, advancing simulation.

### 2. Does the existing Synthetic Demo add meaningful functionality beyond the mid-semester version?
**No.** The Synthetic Demo in `dashboard/app.py` is identical to the mid-semester prototype. It displays slices of the pre-generated batch file, contains literal placeholder text for anomaly score timelines and explanations, and hardcodes drift/robustness tables.

### 3. Do incoming telemetry packets currently trigger end-to-end anomaly detection?
**No.** In the Telemetry Protocol Stream mode, packets are validated for JSON types and stored in a memory buffer. They are never scored by an anomaly detection model, and no alarms are triggered.

### 4. What is the single most important missing capability?
**A closed-loop runtime pipeline connecting a live stateful process simulation to online model inference in the dashboard.** (Specifically: `Operator Action / Fault Injection -> Physics Simulation Step -> Online Model Scoring -> Live Alarm / Strip Chart Update`).

### 5. What should we implement next to make the project demonstrably interactive?
**Implement Phase 8: The Stateful Interactive Process Simulation & Live Inference Engine**, consisting of:
1. A stateful physical simulation loop (`LiveProcessSimulator`) with operator controls (pump speed, valves).
2. An interactive fault-injection console (sensor stuck, bias drift, pump trip).
3. Live online scoring adapter wiring new observations into the existing fitted synthetic model bundle.
4. Real-time dynamic strip charts displaying changing telemetry, scores, and alert transitions simultaneously.
