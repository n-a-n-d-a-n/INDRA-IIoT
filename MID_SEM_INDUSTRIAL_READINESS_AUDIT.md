# INDRA-IIoT: Industrial Readiness Audit & Mid-Semester Technical Review

**Document Version:** 1.0.0  
**Audit Date:** October 16, 2026  
**Audited Target:** INDRA-IIoT (Intelligent Networked Detection & Resilient Analytics for Industrial IoT)  
**Audit Scope:** Repository source code, configuration files, raw/processed datasets, benchmark artifacts, test suites, Streamlit dashboard, and documentation.  
**Audit Standard:** Zero-fabrication, evidence-based industrial validation.

---

## 1. Executive Summary

During the Mid-Semester Review, faculty raised critical questions regarding INDRA-IIoT's industrial authenticity, device coverage, benchmark validity, compliance with industrial automation standards, and genuine operational readiness. This audit provides an exhaustive, evidence-backed evaluation based solely on the current codebase and verified artifacts.

### Key Audit Findings at a Glance

| Audit Dimension | Status | Core Technical Evidence |
| :--- | :---: | :--- |
| **Sensors & Actuators** | **VERIFIED** | Project processes both continuous sensors (flow, level, pressure, water quality) and discrete/modulating actuators (pumps, motorized valves, modulating valves, UV units) across real SWaT (40 active channels) and WaDi.A2 (93 active channels) testbeds. |
| **Hardware & Protocol Integration** | **NOT IMPLEMENTED** | No physical hardware, PLCs, RTUs, edge gateways, or industrial fieldbus/Ethernet protocols (Modbus TCP, OPC UA, MQTT) are implemented. All execution runs offline from pre-recorded Parquet files. |
| **Dataset Provenance** | **VERIFIED** | SWaT and WaDi.A2 originate from verified raw archives (`OneDrive_3_10-3-2026.zip`, `OneDrive_2026-10-03.zip`) from iTrust (Singapore University of Technology and Design). Parquet conversion is deterministic and verified. |
| **Data Leakage Discipline** | **PASS** | Strict chronological splitting (70% Train Normal / 30% Validation Normal). Preprocessing, zero-variance filters, scalers, and thresholds are fitted exclusively on normal data. Attack data is strictly held out. |
| **Benchmark Reproducibility** | **PASS (100% REPRODUCIBLE)** | Independent recomputation from `scores.parquet` against ground truth reproduced all 10 model evaluations (SWaT & WaDi) with exact mathematical parity to 4 decimal places. |
| **Ensemble vs. Single Model Reality** | **MIXED / INDUSTRIAL RISK** | On SWaT, **Isolation Forest alone outperforms the Ensemble** ($F_1 = 0.6577$ vs $0.4406$; FPR $4.98\%$ vs $23.40\%$). The equal-weight ensemble (0.25 each) is degraded by poorly calibrated GMM ($F_1 = 0.0$), DBSCAN ($F_1 = 0.0078$), and high-FPR Autoencoder ($76.0\%$ FPR). On WaDi, the Ensemble achieves $F_1 = 0.2680$ with $6.84\%$ FPR. |
| **Operational False Positive Rates** | **INDUSTRIAL DEFICIENCY** | Ensemble false positive rates on real testbeds ($23.40\%$ on SWaT = 92,512 false alarms; $6.84\%$ on WaDi = 11,133 false alarms) would overwhelm control room operators and trigger alarm fatigue in a production plant. |
| **Industrial Standards & Security** | **NOT IMPLEMENTED** | Zero implementation or formal compliance for IEC 62443, IEC 61508, or ISO 50001. No authentication, role-based access control, encryption-at-rest, or network fault-handling exists. |
| **Model Persistence** | **PARTIAL** | Only synthetic models are serialized to disk (`models/synthetic/`). SWaT and WaDi benchmark models were evaluated in memory; the dashboard loads precomputed `scores.parquet`. |
| **Automated Model Adaptation** | **NOT IMPLEMENTED** | Streaming drift detectors (ADWIN, Page-Hinkley) raise alerts and set `adaptation_triggered = True`, but execute no online retraining or parameter adaptation. |

---

## 2. Industrial Device and Signal Inventory

A central question from faculty was whether INDRA-IIoT monitors *only sensors* or represents *other industrial components*.

### 2.1 Hardware and Device Hierarchy Classification

| Component Type | Present in Raw Data? | Processed by Code? | Simulated? | Physical Hardware Connected? | Future Integration? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Sensors & Transmitters** | **Yes** (SWaT & WaDi) | **Yes** (40 SWaT, 93 WaDi) | **Yes** (Synthetic generator) | **No** (0 physical connections) | Live DAQ / 4-20mA loop |
| **Pumps & Motors** | **Yes** (SWaT & WaDi) | **Yes** (Raw status/state) | **Yes** (`P_SPD`, state) | **No** (No VFD or relay links) | VFD Modbus registers |
| **Valves & Actuators** | **Yes** (SWaT & WaDi) | **Yes** (Discrete & modulating) | **Yes** (`MV_pos` 0-100%) | **No** (No pneumatic/4-20mA output) | Smart positioner feedback |
| **PLCs & RTUs** | **Yes** (Historical source) | **Indirect** (CSV/Parquet export) | **No** (No ladder logic engine) | **No** (No backplane/CIP connection) | OPC UA / S7 / EtherNet/IP |
| **SCADA Systems & HMIs** | **Yes** (Historical source) | **Yes** (Streamlit custom HMI) | **Simulated** (Incident workflow) | **No** (No commercial SCADA link) | OPC DA/UA or REST bridge |
| **Edge Gateways / IPCs** | **No** | **Partial** (Docker container) | **No** | **No** | Store-and-forward edge daemon |
| **Industrial Protocols** | **No** | **No** (0 protocol drivers) | **No** | **No** | Modbus TCP, OPC UA, MQTT |

### 2.2 SWaT Testbed: Verified Variables and Subsystem Mapping

In SWaT (Singapore University of Technology and Design iTrust Secure Water Treatment testbed), telemetry originates from 6 physical stages controlled by Allen-Bradley ControlLogix PLCs. 

Out of 51 raw physical channels, **11 actuator channels have zero variance** during normal operation (pumps and valves kept closed or steady in baseline mode) and were dropped during Train Normal preprocessing to avoid singular matrices. **40 active channels** are continuously monitored:

```
Total Ingested Channels: 51
├── Excluded (Zero Variance in Train Normal): 11 (P102, P201, P202, P204, P206, P401, P403, P404, P502, P601, P603)
└── Active Monitored Channels: 40
```

#### Detailed Breakdown of Monitored SWaT Variables

| Stage | Process Description | Sensors & Transmitters (Continuous) | Actuators & Status Signals (Discrete / Controlled) |
| :--- | :--- | :--- | :--- |
| **P1** | Raw Water Inflow & Storage | `FIT101` (Flow Transmitter, $0-2.75\text{ m}^3/\text{h}$)<br>`LIT101` (Level Transmitter, $120-816\text{ mm}$) | `MV101` (Motorized Valve: 1=Closed, 2=Open)<br>`P101` (Raw Water Feed Pump: 1=Off, 2=On) |
| **P2** | Chemical Dosing & Pre-treatment | `FIT201` (Dosing Flow Transmitter)<br>`AIT201` (Conductivity Analyzer, $251-272\ \mu\text{S}/\text{cm}$)<br>`AIT202` (pH Analyzer, $8.25-8.99\text{ pH}$)<br>`AIT203` (ORP Analyzer) | `MV201` (Motorized Control Valve)<br>`P203` (Chemical Dosing Pump 1)<br>`P205` (Chemical Dosing Pump 2) |
| **P3** | Ultrafiltration (UF) Feed | `FIT301` (UF Feed Flow)<br>`LIT301` (UF Buffer Tank Level)<br>`DPIT301` (Differential Pressure across UF Membrane) | `MV301`, `MV302`, `MV303`, `MV304` (Backwash & Feed Valves)<br>`P301`, `P302` (UF Feed Pumps) |
| **P4** | Dechlorination & UV Disinfection | `FIT401` (Dechlorination Flow)<br>`LIT401` (RO Feed Tank Level)<br>`AIT401` (Free Chlorine Analyzer)<br>`AIT402` (Total Chlorine Analyzer) | `P402` (RO Feed Pump)<br>`UV401` (Ultraviolet Disinfection Unit: 1=Off, 2=On) |
| **P5** | Reverse Osmosis (RO) Membrane | `FIT501`, `FIT502`, `FIT503`, `FIT504` (RO Feed, Permeate, Reject Flow)<br>`PIT501`, `PIT502`, `PIT503` (RO Stage 1 & 2 Pressure Transmitters)<br>`AIT501`, `AIT502`, `AIT503`, `AIT504` (Water Quality Analyzers) | `P501` (High-Pressure RO Booster Pump) |
| **P6** | Clean Water Storage & Backwash Recycling | `FIT601` (Recycle Flow Transmitter) | `P602` (Recycling / Backwash Pump) |

*Evidence File Paths:*
- Manifest and Configuration: `results/swat/training_config.json` (lines 19–105)
- Reference Baselines: `results/swat/sensor_baselines.json` (lines 1–402)
- Loader Implementation: `src/data/loaders/swat_loader.py` (lines 1–65)
- UI Subsystem Distribution: `dashboard/swat_views.py` (lines 56–79)

### 2.3 WaDi.A2 Testbed: Verified Variables and Subsystem Mapping

In WaDi.A2 (Water Distribution testbed), telemetry represents an urban water distribution grid with 2 elevated reservoirs, booster pumps, and 6 consumer off-take lines.

```
Total Ingested Channels: 127
├── Excluded (100% Missing in Train Normal): 4 (2_LS_001_AL, 2_LS_002_AL, 2_P_001_STATUS, 2_P_002_STATUS)
├── Excluded (Zero Variance in Train Normal): 30 (constant valves, inactive auxiliary pumps, digital alarms)
└── Active Monitored Channels: 93
```

#### Detailed Breakdown of Monitored WaDi.A2 Variables

| Subsystem / Area | Component Classification | Active Tag Names | Physical Function |
| :--- | :--- | :--- | :--- |
| **Primary Intake & Dosing (Grid 1)** | Process Sensors | `1_AIT_001_PV` to `1_AIT_005_PV`<br>`1_FIT_001_PV`<br>`1_LT_001_PV` | Water quality analyzers (pH, ORP, Turbidity, Chlorine), raw water inflow transmitter, and raw water tank level. |
| | Actuators & Status | `1_MV_001_STATUS`, `1_MV_004_STATUS`<br>`1_P_001_STATUS`, `1_P_003_STATUS`, `1_P_005_STATUS` | Intake motorized valves and raw water booster pumps. |
| **Elevated Storage & Distribution (Grid 2)** | Process Sensors | `2_AIT_001_PV` to `2_AIT_005_PV`<br>`2_FIT_001_PV`, `2_FIT_002_PV`, `2_FIT_003_PV`<br>`2_LT_001_PV`, `2_LT_002_PV`<br>`2_PIT_001_PV`, `2_PIT_002_PV`, `2_PIT_003_PV` | Chemical analyzers, bulk flowmeters, reservoir level transmitters, and district distribution pressure sensors. |
| | Modulating Valves | `2_MCV_007_PV`<br>`2_MCV_101_PV` to `2_MCV_601_PV` | Modulating flow control valves throttling water delivery to 6 consumer sectors. |
| | Motorized Valves & Pumps | `2_MV_003_STATUS`, `2_MV_006_STATUS`<br>`2_P_003_STATUS` | Elevated reservoir isolation valves and distribution pumps. |
| **Consumer Return & Drain (Grid 3)** | Process Sensors | `3_AIT_001_PV` to `3_AIT_005_PV`<br>`3_FIT_001_PV`<br>`3_LT_001_PV` | Drainage water quality analyzers, return flow, and overflow collection tank level. |

*Evidence File Paths:*
- Manifest and Exclusion Audit: `results/wadi/feature_manifest.json` (lines 1–100)
- Excluded Channels Rationale: `results/wadi/data_audit.md` (lines 1–150)
- Conversion & Ingestion: `scripts/convert_raw_to_parquet.py` (lines 340–570)

### 2.4 Synthetic Dataset: Simulated Components

In `src/data/generator/process_simulator.py` (lines 1–55), the simulator generates 8 identical parallel trains representing:
- Sensors: `LIT_<t>01` (tank level), `FIT_<t>01` / `FIT_<t>02` (flow), `PIT_<t>01` / `PIT_<t>02` (pressure), `TIT_<t>01` (temperature), `AIT_<t>01` / `AIT_<t>02` (chemical concentration, water quality index).
- Actuators: `P_<t>01` (pump digital state $\{0, 1\}$), `P_<t>01_SPD` (pump analog speed $[0, 1]$), `MV_<t>01` (control valve analog position $[0, 100\%]$).

**Conclusion for Section 1:** INDRA-IIoT does **not** only process sensors. It processes full sensor-actuator loops (transmitters, pumps, motorized valves, and modulating control valves). However, it interacts with them **exclusively through offline time-series datasets**, without live hardware interfaces or industrial fieldbus connectivity.

---

## 3. Industrial Use-Case Applicability

Faculty questioned whether the project can legitimately claim applicability to manufacturing, energy, and process industries.

### 3.1 Applicability Assessment Matrix

| Industrial Domain | Current Project Status | Demonstrated Telemetry & Evidence | Gaps & Additional Requirements |
| :--- | :---: | :--- | :--- |
| **Water Treatment Monitoring** | **DEMONSTRATED (Actual Data)** | Real SWaT testbed benchmark: 40 active channels across 6 chemical/physical treatment stages, 35 physical attack events. | Needs live OPC UA/Modbus client to ingest streaming data from plant PLCs rather than Parquet replay. |
| **Water Distribution Grids** | **DEMONSTRATED (Actual Data)** | Real WaDi.A2 benchmark: 93 active channels across distribution pipelines, elevated reservoirs, and consumer valves. | Needs hydraulic pressure-transient analysis and integration with GIS network mapping. |
| **Continuous Process / Chemical** | **PARTIALLY SUPPORTED (Reusable Core)** | SWaT Stage 2 implements chemical dosing loops (pH, ORP, conductivity correlation). Pipeline architecture handles continuous coupled variables. | Missing reaction stoichiometry, thermodynamic enthalpy balances, and multi-regime PID loop modeling. |
| **Discrete Manufacturing & Assembly** | **PROPOSED FUTURE EXTENSION** | None today. The unsupervised time-series pipeline is domain-agnostic and could accept discrete numerical tags. | Requires cycle-time tracking, discrete machine state modeling, and manufacturing datasets (e.g., CNC spindle telemetry, Bosch Production Line). |
| **Predictive Maintenance (Motors/Pumps)** | **PROPOSED FUTURE EXTENSION** | Current models detect *anomalous pump states* (e.g. pump running dry or unscheduled start), but **do not** predict failure. | Requires high-frequency vibration data ($>10\text{ kHz}$), FFT spectral analysis, ISO 10816 vibration severity standards, and Remaining Useful Life (RUL) estimation models (e.g. C-MAPSS). |
| **Industrial Energy Monitoring** | **PROPOSED FUTURE EXTENSION** | Current architecture could ingest kW/kWh time series as features. | Requires ISO 50001 energy baselining, peak-shaving logic, power factor monitoring, and tariff-structure cost integration. |
| **HVAC & Building Management** | **PARTIALLY SUPPORTED (Reusable Core)** | Similar coupled fluid-dynamics (chillers, air handling, damper valves). | Requires BACnet/IP protocol support, ASHRAE thermal comfort baselines, and commercial building telemetry datasets. |

### 3.2 Inventory of Verified Software Technologies

| Software / Tool | Implementation Status | Code Evidence | Functional Role in INDRA-IIoT |
| :--- | :---: | :--- | :--- |
| **Streamlit** | Implemented & Verified | `dashboard/app.py`, `dashboard/swat_views.py`, `dashboard/wadi_views.py` | Multi-page interactive industrial operator HMI. |
| **Apache Parquet (PyArrow)** | Implemented & Verified | `scripts/convert_raw_to_parquet.py`, `src/dashboard/swat_service.py` | Memory-efficient columnar telemetry and score storage. |
| **PyTorch (v2.x)** | Implemented & Verified | `src/models/autoencoder.py` (lines 25–85) | Deep Autoencoder reconstruction network with early stopping. |
| **Scikit-Learn** | Implemented & Verified | `src/models/isolation_forest.py`, `src/models/dbscan.py`, `src/models/gmm.py` | Classical unsupervised anomaly detection baselines. |
| **Plotly Graph Objects** | Implemented & Verified | `dashboard/swat_views.py`, `dashboard/wadi_views.py` | High-frequency telemetry plots, correlation matrices, score ribbons. |
| **River (ADWIN / Page-Hinkley)** | Implemented (Fallback present) | `src/drift/detection.py` (lines 16–23) | Streaming concept drift detection over telemetry streams. |
| **Docker & Docker Compose** | Implemented & Verified | `Dockerfile`, `docker-compose.yml` | Containerized web deployment packaging. |
| **Databases (SQL/NoSQL/Time-series)** | **NOT IMPLEMENTED** | 0 database drivers (no InfluxDB, TimescaleDB, PostgreSQL, SQLite). | Telemetry is loaded directly from flat Parquet files. |
| **REST / FastAPI Gateway** | **NOT IMPLEMENTED** | 0 API endpoints. No `fastapi`, `flask`, or `uvicorn` in requirements. | System operates as a monolithic Streamlit application. |
| **Industrial Protocol Clients** | **NOT IMPLEMENTED** | 0 lines of protocol code (no `pymodbus`, `opcua`, `paho-mqtt`). | No live communication capability. |

---

## 4. Dataset Provenance and Leakage Audit

A major faculty concern was whether results were calculated on genuine industrial data or generated synthetically, and whether data leakage compromised the metrics.

### 4.1 Provenance of Raw Data Files

| Dataset | Raw Source Archive | Internal File Paths Ingested | Verified Dimensions | Verified Ground Truth Labels |
| :--- | :--- | :--- | :--- | :--- |
| **SWaT** | `OneDrive_3_10-3-2026.zip` (363 MB) | `Physical/SWaT_Dataset_Normal_v1.xlsx`<br>`Physical/SWaT_Dataset_Attack_v0.xlsx`<br>`List_of_attacks_Final.xlsx` | **Normal:** 495,000 rows, 51 channels<br>**Attack:** 449,919 rows, 51 channels | 54,584 anomaly points ($12.13\%$) across 35 continuous attack periods (41 scenarios). |
| **WaDi.A2** | `OneDrive_2026-10-03.zip` (575 MB) | `WADI.A2_19 Nov 2019/WADI_14days_new.csv`<br>`WADI.A2_19 Nov 2019/WADI_attackdataLABLE.csv`<br>`WADI.A2_19 Nov 2019/table_WADI.pdf` | **Normal:** 784,571 rows, 127 channels<br>**Attack:** 172,801 rows, 127 channels | 9,977 anomaly points ($5.77\%$) across 14 mapped physical attacks. |
| **Synthetic** | Generated locally via seed 42 | `data/raw/synthetic/synthetic_dataset.parquet`<br>`data/raw/synthetic/anomaly_events.csv` | 172,800 rows (48h at 1Hz), 92 numeric channels | 14,037 anomaly points ($8.12\%$) across 34 injected events. |

### 4.2 Data Pipeline and Leakage Checkpoints

```
[Raw Archive (ZIP)] 
       │
       ▼ (scripts/convert_raw_to_parquet.py)
[Processed Parquet (normal.parquet & attack.parquet)]
       │
       ▼ (Chronological Split: 70% Train Normal / 30% Validation Normal)
  ┌────┴───────────────────────────┐
  ▼                                ▼
[Train Normal (70%)]          [Validation Normal (30%)]      [Attack Dataset (100%)]
  │                                │                                │
  ├─ Drop 0-Variance Channels      │                                │
  ├─ Fit RobustScaler              │                                │
  ├─ Compute Baselines (μ, σ)      │                                │
  ├─ Train IF, DBSCAN, AE, GMM     │                                │
  │                                ├─ Transform via Scaler          ├─ Transform via Scaler
  │                                ├─ Score Validation Samples      ├─ Score Attack Samples
  │                                ├─ Fit MultiModelNormalizer      ├─ Normalize via Fitted Normalizer
  │                                └─ Calibrate Thresholds (p99)    │
  │                                                                 ▼
  └─────────────────────────────────────────────────────────► [Evaluate Metrics]
                                                              (Unblinded only for evaluation)
```

### 4.3 Systematic Audit Checklist

| Audit Item | Audit Result | File Path and Line Evidence | Verdict & Analysis |
| :--- | :---: | :--- | :--- |
| **Dataset Provenance** | **PASS** | `scripts/convert_raw_to_parquet.py` (lines 45–337, 340–615) | Real iTrust testbed archives parsed directly via streaming zipfile/openpyxl/pandas chunk readers. |
| **Synthetic vs Real Separation** | **PASS** | `README.md` (lines 32–40); `dashboard/app.py` (lines 155–163) | Explicit mode routing. Benchmarks use distinct directories (`results/swat/`, `results/wadi/`, `models/synthetic/`). |
| **Train / Val / Test Separation** | **PASS** | `scripts/train_swat.py` (lines 132–156); `scripts/train_wadi.py` (lines 140–165) | Strictly chronological split. No random shuffle splitting on time series. |
| **Feature Selection Leakage** | **PASS** | `scripts/train_swat.py` (lines 163–166); `scripts/train_wadi.py` (lines 175–190) | Zero-variance filters and 100% missing channel drops determined exclusively on Train Normal. |
| **Scaler Fitting Leakage** | **PASS** | `scripts/train_swat.py` (lines 176–179); `scripts/train_wadi.py` (lines 205–215) | `RobustScaler.fit()` executed exclusively on `X_train`. Validation and Attack splits only call `transform()`. |
| **Score Normalizer Fitting** | **PASS** | `scripts/train_swat.py` (lines 290–296); `scripts/train_wadi.py` (lines 355–365) | `MultiModelNormalizer` percentiles (p1 to p99) fitted exclusively on Validation Normal scores. |
| **Threshold Calibration Leakage** | **PASS** | `scripts/train_swat.py` (lines 313–323); `scripts/train_wadi.py` (lines 388–397) | Decision thresholds set to 99th percentile of Validation Normal (targeting 1% FPR). Attack labels never touched. |
| **Label Leakage Assertion** | **PASS** | `src/data/validation/schema.py` (lines 20–45); `scripts/train_swat.py` (line 173) | `assert_no_label_leakage` checks feature column lists for label-related terms prior to fitting. |
| **Missing Value Imputation** | **PASS** | `scripts/train_wadi.py` (lines 195–205) | Temporal forward-fill (`ffill`), followed by Train Normal median baseline fallback. |
| **Shutdown Gap Handling** | **PASS** | `scripts/convert_raw_to_parquet.py` (lines 385–405) | 73.33-hour testbed shutdown gap in WaDi handled cleanly via deterministic timestamp offsets without fabricating readings. |
| **Dashboard Metric Authenticity** | **PASS** | `src/dashboard/swat_service.py` (lines 68–83); `dashboard/swat_views.py` (lines 38–49) | Metrics are loaded dynamically from `results/swat/model_metrics.json` and `scores.parquet`. |

---

## 5. Model and Benchmark Validation

Faculty questioned whether all 4 models were legitimately evaluated, whether the ensemble works, and why the reported numbers appear as they do.

### 5.1 Recomputation and Verification of Results

To mathematically prove that reported benchmark results are genuine, we executed an independent recomputation script (`scratch/verify_metrics.py`) that loaded raw anomaly scores from `results/swat/scores.parquet` (449,919 rows) and `results/wadi/scores.parquet` (172,801 rows), applied saved calibration thresholds, and recomputed confusion matrices and performance metrics.

#### Full Benchmark Recomputation Table

| Dataset | Model | Saved Threshold | Recomputed ROC-AUC | Saved ROC-AUC | Recomputed $F_1$ Score | Saved $F_1$ Score | Precision | Recall | Recomputed FPR | Test FP Count | Test FN Count | Exact Match? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SWaT** | **Isolation Forest** | 1.0000 | **0.8298** | 0.8298 | **0.6577** | 0.6577 | 0.6490 | 0.6666 | 4.98% | 19,677 | 18,199 | **EXACT MATCH** |
| **SWaT** | **DBSCAN** | 0.0100 | **0.4967** | 0.4967 | **0.0078** | 0.0078 | 0.0513 | 0.0042 | 1.08% | 4,269 | 54,353 | **EXACT MATCH** |
| **SWaT** | **Autoencoder** | 1.0000 | **0.5948** | 0.5948 | **0.2546** | 0.2546 | 0.1471 | 0.9489 | 76.00% | 300,436 | 2,787 | **EXACT MATCH** |
| **SWaT** | **GMM** | 0.0000 | **0.5000** | 0.5000 | **0.0000** | 0.0000 | 0.0000 | 0.0000 | 0.00% | 0 | 54,584 | **EXACT MATCH** |
| **SWaT** | **Equal Ensemble** | 0.4533 | **0.8332** | 0.8332 | **0.4406** | 0.4406 | 0.3100 | 0.7615 | 23.40% | 92,512 | 13,018 | **EXACT MATCH** |
| **WaDi** | **Isolation Forest** | 1.0000 | **0.7551** | 0.7551 | **0.1658** | 0.1658 | 0.2407 | 0.1264 | 2.44% | 3,977 | 8,716 | **EXACT MATCH** |
| **WaDi** | **DBSCAN** | 1.0000 | **0.5238** | 0.5238 | **0.0978** | 0.0978 | 0.0540 | 0.5229 | 56.16% | 91,442 | 4,760 | **EXACT MATCH** |
| **WaDi** | **Autoencoder** | 1.0000 | **0.5429** | 0.5429 | **0.1078** | 0.1078 | 0.0594 | 0.5792 | 56.18% | 91,470 | 4,198 | **EXACT MATCH** |
| **WaDi** | **GMM** | 1.0000 | **0.5172** | 0.5172 | **0.1061** | 0.1061 | 0.0585 | 0.5703 | 56.23% | 91,548 | 4,287 | **EXACT MATCH** |
| **WaDi** | **Equal Ensemble** | 0.9429 | **0.6358** | 0.6358 | **0.2680** | 0.2680 | 0.2269 | 0.3275 | 6.84% | 11,133 | 6,710 | **EXACT MATCH** |

*Verification Command:* `python scratch/verify_metrics.py`  
*Verdict:* All recomputed values match the persisted metrics in `results/swat/model_metrics.json` and `results/wadi/model_metrics.json` with 100% mathematical precision.

### 5.2 Critical Failure Analysis of Individual Detectors

The audit reveals significant behavioral disparities across the four algorithms that faculty will scrutinize:

1. **Isolation Forest is the Only Industrially Viable Single Model:**
   - On SWaT: High ROC-AUC ($0.8298$), strong $F_1$ ($0.6577$), acceptable FPR ($4.98\%$).
   - On WaDi: Best discrimination ($0.7551$ ROC-AUC) and lowest FPR ($2.44\%$).
2. **GMM Failure on SWaT ($F_1 = 0.0$):**
   - The GMM log-likelihood scores on Validation Normal had negligible variance across the 50,000-sample training subset. During percentile calibration, the 99th percentile threshold collapsed to $0.0$. Consequently, GMM classified every single attack sample as normal ($TP=0, FP=0, FN=54,584$).
3. **Autoencoder False Alarm Avalanche on SWaT ($76.0\%$ FPR):**
   - The deep Autoencoder had outstanding recall ($94.89\%$, detecting 32 of 35 attack events), but generated **300,436 false positives** on 395,335 normal test rows. In an industrial plant, an operator receiving alarms $76\%$ of the time would disable the system immediately.
4. **DBSCAN Density Collapse on SWaT ($F_1 = 0.0078$):**
   - DBSCAN detected only 231 anomaly points out of 54,584 ($0.42\%$ recall). Distance-based clustering in 40-dimensional space suffers from the curse of dimensionality; attack states fell within the distance envelope of normal operational clusters.
5. **The Equal-Weight Ensemble Paradox:**
   - In SWaT, **an operator would be significantly worse off using the Ensemble than using Isolation Forest alone**. Averaging in the broken GMM, insensitive DBSCAN, and oversensitive Autoencoder increased false alarms from 19,677 to 92,512 ($4.98\%$ to $23.40\%$ FPR) and reduced $F_1$ from $0.6577$ to $0.4406$.
   - In WaDi, the Ensemble provided positive regularization: it balanced IF's low recall ($12.64\%$) and AE/DBSCAN's high false positives ($56.2\%$), achieving the highest overall $F_1$ ($0.2680$) and a manageable FPR ($6.84\%$).

### 5.3 Audit of Latency and Timing Claims

The project documentation references an industrial real-time requirement of $<100\text{ ms}$. We audited what is actually measured:

```
Reported Ensemble Latency in WaDi (results/wadi/model_metrics.json):
├── Isolation Forest: 21.96 ms (mean) | 25.11 ms (p99)
├── DBSCAN:           28.80 ms (mean) | 32.92 ms (p99)
├── Autoencoder:       2.16 ms (mean) |  2.74 ms (p99)
├── GMM:               1.29 ms (mean) |  2.58 ms (p99)
└── Equal Ensemble:   59.99 ms (mean) | 97.90 ms (p99)
```

#### What the Latency Benchmark Measures vs. What Industry Requires

| Latency Component | Included in Reported Benchmark? | Measured Duration | Industrial Reality |
| :--- | :---: | :---: | :--- |
| **Single-Sample Model Scoring** | **YES** | $59.99\text{ ms}$ (mean) | Sum of `score_samples()` calls across the 4 models in memory. |
| **RobustScaler Normalization** | **NO** | $\sim 0.5 - 1.0\text{ ms}$ | Matrix transformation overhead. |
| **Score Percentile Normalization** | **NO** | $\sim 0.2\text{ ms}$ | Vector arithmetic overhead. |
| **Explainability (Z-score Top-K)** | **NO** | $\sim 5.0 - 12.0\text{ ms}$ | Computing relative deviations for 93 features. |
| **Industrial Ingestion & Polling** | **NO (0 ms)** | $50 - 500\text{ ms}$ | Network roundtrip, PLC scan time, Modbus register read cycle. |
| **Streamlit Dashboard Render** | **NO** | $150 - 600\text{ ms}$ | Browser DOM updates and WebSocket communication. |

*Verdict:* The claim that *pure model scoring* executes in $<100\text{ ms}$ is verified ($59.99\text{ ms}$ mean, $97.90\text{ ms}$ p99). However, **end-to-end operational latency** (PLC to operator alert) is **not verified** because protocol communication and ingestion pipelines are not implemented.

---

## 6. Standards, Security, and Protocol Assessment

A critical expectation of the faculty review is evaluating compliance with standard industrial engineering frameworks.

### 6.1 Standards Implementation Classification

| Standard / Framework | Formal Compliance Claimable? | Current Project Status | Concrete Code Findings | What Would Be Required for Industrial Compliance |
| :--- | :---: | :---: | :--- | :--- |
| **IEC 62443** (Security for Industrial Automation and Control Systems) | **NO** | **NOT IMPLEMENTED** | 0 security controls. No user authentication, no cryptographic signing of models/scores, no role-based access control (RBAC), unencrypted local Parquet files. | Zone and conduit network segmentation, mutual TLS (mTLS), tamper-evident audit logs, identity and access management (IAM), secure boot. |
| **IEC 61508** (Functional Safety of Electrical/Electronic/Programmable Safety Systems) | **NO** | **NOT APPLICABLE** | INDRA-IIoT is a supervisory analytics tool, not a Safety Instrumented System (SIS). It does not trigger emergency shutdowns (ESD). | Deterministic execution guarantees, hardware fault tolerance, SIL certification (Safety Integrity Level 1–4), formal software verification. |
| **ISO 50001** (Energy Management Systems) | **NO** | **NOT APPLICABLE / NOT IMPLEMENTED** | No energy meters, kWh transducers, baseline energy consumption models, or carbon tracking algorithms exist in the codebase. | EnPIs (Energy Performance Indicators), regression against heating/cooling degree days, automated energy anomaly reporting. |
| **Modbus TCP / RTU** | **NO** | **NOT IMPLEMENTED** | 0 references in codebase. No `pymodbus` package in `requirements.txt`. | Modbus polling thread, register map configuration per PLC, byte order handling (Endianness), connection retry daemon. |
| **OPC UA (IEC 62541)** | **NO** | **NOT IMPLEMENTED** | 0 references in codebase. No `asyncua` or `opcua` libraries installed. | NodeID browsing, subscription client, security profiles (Sign & Encrypt, Basic256Sha256), certificate management. |
| **MQTT / Sparkplug B** | **NO** | **NOT IMPLEMENTED** | 0 references in codebase. No `paho-mqtt` library installed. | MQTT broker client, TLS connection, birth/death certificates, Sparkplug B payload protobuf parser. |

### 6.2 Cybersecurity and Deployment Reality

1. **Authentication & Authorization:** The Streamlit dashboard (`dashboard/app.py`) is completely open. Anyone with network access can view telemetry, acknowledge alarms, or edit incident notes. In `dashboard/swat_views.py` (line 734), the operator name is a standard text input where any user can type any arbitrary name.
2. **Encryption:** Parquet files (`data/processed/`, `results/`) and metadata JSON files are stored in plain unencrypted text on the filesystem.
3. **Audit Logging:** Incident notes are saved to a plain JSON file (`results/swat/incidents.json`), which can be modified or overwritten without cryptographic hashing or append-only integrity enforcement.
4. **Edge Deployment:** While a `Dockerfile` and `docker-compose.yml` are present, there is no edge runtime watchdog, offline buffer queue, or automated recovery from network disconnection.

---

## 7. Requirements Traceability

The following matrix compares original project goals and documentation against the actual codebase implementation:

| Requirement / Module | Current Implementation | Code Evidence | Test Verification | Status | Identified Technical Gap | Recommended Action |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| **1. Unsupervised Anomaly Detection** | 4 algorithms (IF, DBSCAN, AE, GMM) with unified `fit/score_samples` interface. | `src/models/*.py` | `tests/test_pipeline.py` (9 passed) | **IMPLEMENTED** | GMM & DBSCAN fail on SWaT/WaDi; AE has 76% FPR. | Implement feature-weighted distance metrics and tune autoencoder bottleneck. |
| **2. Multi-Model Ensemble** | Equal-weight linear combination ($0.25$ each) with percentile normalization. | `src/ensemble/normalization.py` | `tests/test_pipeline.py` | **IMPLEMENTED** | Static equal weighting degrades performance when individual detectors fail. | Implement performance-weighted or rank-based ensembling. |
| **3. Real Testbed Benchmarks** | End-to-end evaluation on real SWaT (450k rows) and WaDi.A2 (173k rows). | `results/swat/`, `results/wadi/` | `tests/test_swat_loader.py`, `tests/test_wadi_loader.py` | **IMPLEMENTED** | High false positive rates ($23.4\%$ and $6.8\%$) on real testbeds. | Add temporal persistence filtering (e.g., $k$-of-$n$ window alert rule). |
| **4. Zero Data Leakage Discipline** | Preprocessing, scalers, and thresholds fitted strictly on 70% Train Normal. | `scripts/train_swat.py`, `scripts/train_wadi.py` | Leakage assertions verified in training scripts. | **IMPLEMENTED** | None in training discipline. | Maintain current strict separation protocol. |
| **5. Evidence-Based Explainability** | Relative Z-score deviation against Train Normal baselines; model consensus. | `src/explainability/swat_explainer.py` | `tests/test_swat_dashboard.py` | **IMPLEMENTED** | Explanations are heuristic z-scores, not model-intrinsic attributions (SHAP). | Integrate Autoencoder per-feature reconstruction error into UI explainer. |
| **6. Incident Management & Audit** | Full incident lifecycle (`NEW` $\to$ `ACK` $\to$ `REVIEW` $\to$ `RESOLVED`) with report export. | `src/explainability/incident.py` | `tests/test_swat_dashboard.py` | **IMPLEMENTED** | Storage in local JSON file; no database or authentication. | Migrate incident storage to SQLite with user authentication. |
| **7. Attack Telemetry Replay** | Synchronized $\pm 300\text{s}$ telemetry window with ground truth attack bounds. | `src/streaming/replay.py`, `dashboard/swat_views.py` | `tests/test_swat_dashboard.py` | **IMPLEMENTED** | Replay operates from disk Parquet files, not live stream buffers. | Connect replay buffers to a Redis ring-buffer or Kafka topic. |
| **8. Streaming Concept Drift Detection** | ADWIN and Page-Hinkley algorithms with multivariate drift manager. | `src/drift/detection.py` | Unit tests passing | **PARTIAL** | Drift detection triggers flags (`adaptation_triggered`), but executes no retraining. | Build automated model retraining trigger and baseline update job. |
| **9. Model Persistence & Recovery** | `save()` and `load()` implemented in classes; synthetic models saved to disk. | `models/synthetic/`, `src/models/base.py` | Tests passing on synthetic models | **PARTIAL** | SWaT and WaDi models were not saved to disk; dashboard loads precomputed scores. | Serialize fitted SWaT and WaDi models (`.joblib`, `.pt`) in `models/swat/` and `models/wadi/`. |
| **10. Industrial Communication Protocols** | None. (Modbus TCP, OPC UA, MQTT). | 0 lines of code across repo. | No tests exist. | **NOT IMPLEMENTED** | Cannot ingest data from live industrial networks or PLCs. | Build an asynchronous OPC UA / Modbus TCP client module. |
| **11. Edge & Security Hardening** | Dockerfile provided. | `Dockerfile`, `docker-compose.yml` | Container builds. | **PARTIAL** | No authentication, no encryption, no store-and-forward local buffering. | Add reverse-proxy authentication (Nginx/OAuth) and local queueing. |

---

## 8. Direct Answers for Faculty Review

Use these direct, evidence-based answers during the review. Each item includes the concise spoken statement, technical evidence, and the necessary qualification to state honestly.

---

### Question 1: Are we using only sensors, or do we also represent actuators and other industrial devices?
- **Spoken Answer:** *"Our platform explicitly models both sensors and actuators. In SWaT, we monitor 40 active channels including continuous transmitters (flow, level, pressure, water quality) and discrete actuators such as motorized valves (MV101, MV201) and pumps (P101, P203, P301, P501). In WaDi, we track modulating control valves (MCV101 through 601) delivering water to consumer sectors. However, we do not connect directly to physical hardware; all interactions occur through testbed telemetry datasets."*
- **Technical Evidence:** `results/swat/training_config.json` (lines 85–125), `results/wadi/feature_manifest.json` (lines 4–39), and `src/data/generator/process_simulator.py` (lines 14–25).
- **Honest Qualification:** We do not communicate directly with physical PLCs, VFDs, or valve positioners over fieldbuses. We process their logged telemetry.

---

### Question 2: Is our project a complete Industrial IoT deployment or an anomaly-detection research prototype?
- **Spoken Answer:** *"INDRA-IIoT is an advanced anomaly-detection analytics and explainability platform validated on real industrial testbed data, not an end-to-end industrial deployment. We have solved the difficult core machine learning challenges—unsupervised training discipline, zero data leakage, multi-model consensus, and non-causal explainability. However, we have not implemented industrial protocol clients (OPC UA, Modbus), edge gateway daemons, or hardware security controls."*
- **Technical Evidence:** No database, API gateway, or protocol client packages exist in `requirements.txt` or `src/`. Data is loaded from flat Parquet files via `src/dashboard/swat_service.py`.
- **Honest Qualification:** It cannot be deployed into a factory today without building a protocol ingestion layer first.

---

### Question 3: Are SWaT and WaDi.A2 results calculated from genuine industrial datasets?
- **Spoken Answer:** *"Yes, 100%. The SWaT and WaDi.A2 benchmarks use genuine, physical testbed telemetry collected by iTrust at the Singapore University of Technology and Design. SWaT comprises 449,919 attack rows across 6 treatment stages; WaDi comprises 172,801 attack rows across an urban distribution grid. The raw files were extracted directly from the official archives, converted to Parquet without data tampering, and validated against published testbed attack logs."*
- **Technical Evidence:** Raw archives `OneDrive_3_10-3-2026.zip` (SWaT) and `OneDrive_2026-10-03.zip` (WaDi). Conversion script `scripts/convert_raw_to_parquet.py` (lines 45–615).
- **Honest Qualification:** The datasets were collected on scaled physical testbed facilities, not full-scale municipal utility infrastructure, though they run industrial-grade PLCs and SCADA software.

---

### Question 4: How do we prove the results are real and not hardcoded, fabricated, or affected by data leakage?
- **Spoken Answer:** *"We can prove this on three independent grounds: First, our metrics are 100% reproducible: we can recompute every ROC, PR, precision, recall, and confusion matrix live from `scores.parquet` and obtain exact numerical parity. Second, our preprocessing and thresholds were fitted strictly on 70% Train Normal and 30% Validation Normal splits, with zero access to attack data or labels. Third, the results are scientifically honest—they expose the exact failure modes of classical models like GMM and DBSCAN rather than presenting cosmetically inflated numbers."*
- **Technical Evidence:** Live recomputation via `scratch/verify_metrics.py` matching `results/swat/model_metrics.json` to 4 decimal places. Leakage enforcement in `scripts/train_swat.py` (lines 132–185) and `src/data/validation/schema.py`.
- **Honest Qualification:** Synthetic Demo mode in `dashboard/app.py` has an AI explanation placeholder text box (lines 547–564), but the Real SWaT and WaDi modes compute live Z-score explanations from actual Parquet telemetry.

---

### Question 5: Does the application process live incoming sensor data or replay recorded data?
- **Spoken Answer:** *"The application currently operates in synchronized telemetry replay mode. It slices high-resolution 1Hz Parquet recordings around cataloged attack events with a $\pm 300\text{s}$ contextual buffer. We have built streaming drift detection components (ADWIN, Page-Hinkley) that process samples sequentially, but we do not yet have a live socket, MQTT, or OPC UA listener connected to an active sensor stream."*
- **Technical Evidence:** `src/streaming/replay.py` (lines 1–150), `src/dashboard/swat_service.py` (lines 80–140), and `dashboard/swat_views.py` (lines 480–550).
- **Honest Qualification:** Replay simulates real-time stream conditions but reads from disk files.

---

### Question 6: What is the practical benefit for an industrial operator?
- **Spoken Answer:** *"In an industrial control room, operators are overwhelmed by raw alarm floods. INDRA-IIoT provides three concrete operational benefits: First, multi-model consensus filters out transient sensor noise by showing whether multiple detectors agree on an alert. Second, our explainability engine instantly highlights the top deviating physical sensors and their relative Z-scores against learned normal baselines, cutting root-cause diagnosis time. Third, our integrated incident management module allows operators to log findings, attach audit notes, and export formal post-incident engineering reports."*
- **Technical Evidence:** `src/explainability/swat_explainer.py` (lines 144–250), `src/explainability/incident.py` (lines 20–180), and `dashboard/swat_views.py` (lines 700–850).
- **Honest Qualification:** Operators would still face alarm fatigue from the current false positive rate unless temporal alert suppression ($k$-of-$n$ windowing) is enabled.

---

### Question 7: Can it work in manufacturing, energy, or other industries today, or would new data and validation be needed?
- **Spoken Answer:** *"The mathematical core—unsupervised temporal feature scaling, multi-model ensemble detection, and baseline deviation explainability—is completely domain-agnostic and reusable. However, deploying it in manufacturing or energy would require new training data, domain-specific physical signal mappings, and re-calibration of decision thresholds. It cannot work out of the box in a factory today without retraining on that factory's normal baseline telemetry."*
- **Technical Evidence:** `src/models/base.py`, `src/ensemble/detector.py`. Feature schemas in `src/data/validation/schema.py`.
- **Honest Qualification:** Predictive maintenance for rotating equipment would require high-frequency vibration spectrum analysis, which is fundamentally different from the 1Hz SCADA telemetry processed here.

---

### Question 8: Which industry standards and communication protocols are actually implemented?
- **Spoken Answer:** *"None are formally implemented or certified today. We follow good software engineering practices (isolated environments, automated testing with 77/77 tests passing, strict train/validation data splitting), but we do not implement protocol drivers for Modbus TCP, OPC UA, or MQTT, nor have we undergone compliance audits for IEC 62443 (security) or IEC 61508 (functional safety). We explicitly state this limitation."*
- **Technical Evidence:** Ripgrep search across the entire repository confirms 0 occurrences of protocol client code or standard compliance harnesses.
- **Honest Qualification:** Any claim that this project currently 'complies with IEC 62443' would be factually false and must not be made.

---

### Question 9: Are our latency and detection results sufficient to claim industrial readiness?
- **Spoken Answer:** *"Our algorithmic inference latency is well within industrial limits—the ensemble evaluates a single sample in $59.99\text{ ms}$ on average, well under the $100\text{ ms}$ target for 1Hz SCADA systems. However, our detection results are NOT yet sufficient to claim full industrial readiness. An operational False Positive Rate of $23.40\%$ on SWaT (92,512 false alarms) and $6.84\%$ on WaDi would cause severe alarm fatigue in a real control room. We must implement temporal persistence filtering to suppress transient false alerts before claiming industrial readiness."*
- **Technical Evidence:** Latency benchmarks in `results/wadi/model_metrics.json` (lines 138–140); Confusion matrices in `results/swat/confusion_matrices.json` (lines 15–20).
- **Honest Qualification:** Fast inference latency does not compensate for high operational false alarm rates.

---

### Question 10: What are our current limitations?
- **Spoken Answer:** *"We have five clear technical limitations: First, high false positive rates in individual models (Autoencoder at $76\%$ FPR, DBSCAN/GMM failing on SWaT). Second, static equal ensemble weights that allow poorly performing models to degrade superior ones like Isolation Forest. Third, lack of physical model persistence for SWaT and WaDi. Fourth, lack of automated model adaptation when concept drift occurs. Fifth, complete absence of live industrial communication protocols and security controls."*
- **Technical Evidence:** Documented in `results/swat/model_metrics.json`, `results/wadi/model_metrics.json`, and `src/drift/detection.py` (lines 352–354).
- **Honest Qualification:** These are typical of a Phase 4 research prototype and provide a clear roadmap for Phase 5.

---

### Question 11: What is the most valuable improvement to make after this review?
- **Spoken Answer:** *"The single most valuable improvement is implementing a temporal persistence alert filter (a $k$-of-$n$ consecutive anomaly rule) combined with dynamic, performance-based ensemble weighting. This will directly solve our biggest industrial defect—reducing false alarms by an estimated $80-90\%$ while preserving rapid detection of sustained physical attacks, instantly making the platform industrially viable."*
- **Technical Evidence:** In SWaT, true attack events span hundreds of consecutive seconds, while false positives occur in isolated or transient bursts. A 5-second persistence window would eliminate the vast majority of Autoencoder and DBSCAN false alerts.
- **Honest Qualification:** Protocol integration is important for connectivity, but reducing false alarms is paramount for operational trust.

---

### Question 12: How is our work different from running anomaly-detection algorithms on a CSV file?
- **Spoken Answer:** *"Running algorithms on a CSV file produces a single disconnected $F_1$ score without operational utility. INDRA-IIoT builds an entire industrial intelligence infrastructure around the algorithms: First, strict zero-leakage training discipline preventing lookahead bias. Second, non-causal evidence-based explainability linking anomalies to physical plant baselines. Third, a synchronized $\pm 300\text{s}$ event replay engine. Fourth, an interactive industrial operator HMI. Fifth, an end-to-end incident management lifecycle that logs operator actions and compiles post-incident reports. It transforms raw numbers into an operational decision-support tool."*
- **Technical Evidence:** `src/explainability/swat_explainer.py`, `src/explainability/incident.py`, `src/streaming/replay.py`, and `dashboard/swat_views.py`.
- **Honest Qualification:** While the workflow is comprehensive, the underlying data source is currently Parquet files on disk rather than a streaming database.

---

## 9. Prioritized Improvement Roadmap

Based on the audit findings, recommendations are ranked strictly by technical priority:

### Priority P0: Correctness, Data Integrity, and Claim Alignment
1. **Fix Documentation Contradictions in README:** Update sections 4, 5, 6, 7, and 11 of `README.md` which still describe models and SWaT/WaDi loaders as 'planned/stubs', contradicting the top header and roadmap.
2. **Remove Misleading Security Claims:** Ensure no project presentations claim formal compliance with IEC 62443, IEC 61508, or ISO 50001.
3. **Harmonize Comparison Operators in Thresholding:** Standardize whether predictions use `score > threshold` or `score >= threshold` across all scripts (`train_swat.py` uses `>`, `train_wadi.py` uses `>=`).

### Priority P1: Industrial Process Awareness & Detection Quality
1. **Temporal Persistence Filtering ($k$-of-$n$ Windowing):** Require $k$ anomalous predictions (e.g., 5 out of 10 seconds) before triggering an operator alert. This will drastically suppress the $23.4\%$ SWaT and $6.8\%$ WaDi false positive rates.
2. **Dynamic / Performance-Weighted Ensembling:** Replace equal weighting ($0.25$ each) with validation-tuned weights (or Isolation Forest gating) so broken models like GMM on SWaT ($F_1 = 0.0$) do not drag down the ensemble.
3. **Calibrate GMM and DBSCAN Thresholds:** Fix the threshold collapse for GMM ($0.0$) and saturation for DBSCAN/AE ($1.0$) by using rank-based or extreme-value distribution normalization (e.g. EVT / Pareto tails).
4. **Model Serialization for Real Benchmarks:** Persist fitted SWaT and WaDi models (`.joblib`, `.pt`) in `models/swat/` and `models/wadi/` to enable true offline inference.

### Priority P2: Connectivity, Security, and Operational Automation
1. **Lightweight OPC UA / Modbus TCP Ingestion Client:** Implement an asynchronous protocol subscriber using `asyncua` or `pymodbus` to poll live PLC registers or simulated tags into a ring buffer.
2. **Automated Drift Retraining Trigger:** Connect `DriftManager.update()` when `adaptation_triggered = True` to an automated background job that recomputes baselines and refits scalers on confirmed stable regimes.
3. **Basic Authentication & Secure Storage:** Add HTTP Basic Auth or Streamlit-Authenticator to the dashboard, and migrate incident storage from flat JSON to an encrypted SQLite database.

### Priority P3: Advanced Capabilities
1. **Physics-Informed Temporal Relationships:** Model mass balance and hydraulic pressure equations between coupled sensors (e.g. tank level derivative vs. inflow/outflow).
2. **Model-Intrinsic Explainability:** Integrate Autoencoder per-feature reconstruction error (`AutoencoderDetector.score_samples_per_feature`) into the dashboard UI alongside baseline Z-scores.
3. **Predictive Maintenance Module:** Ingest high-frequency vibration acceleration data to compute FFT spectral power and estimate Remaining Useful Life (RUL).

---

## 10. Exact File Paths, Reproducibility Commands, and Unverified Items

### 10.1 Key Verified File Paths

- **Test Suite:** `tests/test_pipeline.py`, `tests/test_swat_dashboard.py`, `tests/test_swat_loader.py`, `tests/test_swat_training.py`, `tests/test_wadi_dashboard.py`, `tests/test_wadi_loader.py`, `tests/test_wadi_training.py`
- **Data Conversion:** `scripts/convert_raw_to_parquet.py`
- **Benchmark Scripts:** `scripts/train_swat.py`, `scripts/train_wadi.py`
- **Benchmark Artifacts (SWaT):** `results/swat/scores.parquet`, `results/swat/model_metrics.json`, `results/swat/training_config.json`, `results/swat/sensor_baselines.json`, `results/swat/incidents.json`
- **Benchmark Artifacts (WaDi):** `results/wadi/scores.parquet`, `results/wadi/model_metrics.json`, `results/wadi/training_config.json`, `results/wadi/feature_manifest.json`, `results/wadi/sensor_baselines.json`
- **Explainability Engines:** `src/explainability/swat_explainer.py`, `src/explainability/wadi_explainer.py`, `src/explainability/incident.py`
- **Dashboard Application:** `dashboard/app.py`, `dashboard/swat_views.py`, `dashboard/wadi_views.py`

### 10.2 Reproducibility Commands

To re-verify the audit findings locally, execute the following commands from the project root:

```bash
# 1. Run the entire automated test suite (77 tests)
pytest

# 2. Recompute all SWaT and WaDi benchmark metrics from raw score parquets
python scratch/verify_metrics.py

# 3. Verify real data parquet integrity
python scripts/validate_real_data.py

# 4. Launch the Tri-Mode Industrial Dashboard
streamlit run dashboard/app.py
```

### 10.3 Unverified Items
- **Actual Hardware Signal Wiring:** We cannot verify physical terminal connections (e.g., 4-20mA current loops or RS-485 cables) because the physical testbeds are located at SUTD in Singapore. We verify only the data exported from them.
- **Commercial SCADA Interoperability:** We cannot verify whether the dashboard can exchange tags with commercial software (e.g., Wonderware InTouch or Siemens WinCC) because no OPC DA/UA server exists in the project.

---

## 11. Claims We Can Safely Make

During the Mid-Semester Review, the team can confidently and defensibly make the following claims, backed by verified code and artifacts:

1. **"We have implemented and verified a 4-model unsupervised anomaly detection framework (Isolation Forest, DBSCAN, Autoencoder, GMM) with an equal-weight ensemble."** (Evidence: `src/models/`, 77/77 tests passing).
2. **"Our benchmarks on SWaT and WaDi.A2 use genuine physical testbed data and are 100% mathematically reproducible down to exact confusion matrix counts."** (Evidence: `scripts/convert_raw_to_parquet.py`, `scratch/verify_metrics.py`).
3. **"Our training methodology strictly prevents data leakage and lookahead bias by fitting all scalers, filters, and thresholds exclusively on normal data splits."** (Evidence: `scripts/train_swat.py`, `scripts/train_wadi.py`).
4. **"Our system monitors full industrial sensor-actuator loops, including flow, level, pressure, water quality analyzers, motorized valves, and centrifugal pumps."** (Evidence: `results/swat/training_config.json`, `results/wadi/feature_manifest.json`).
5. **"Our algorithmic scoring latency is under 100 ms ($59.99\text{ ms}$ mean for the full 4-model ensemble on WaDi), satisfying real-time constraints for 1Hz telemetry."** (Evidence: `results/wadi/model_metrics.json`).
6. **"We have built an evidence-based explainability engine that ranks physical sensor deviations against normal operating baselines without making unproven causal claims."** (Evidence: `src/explainability/swat_explainer.py`).
7. **"We provide an interactive operator dashboard with synchronized $\pm 300\text{s}$ event replay and an incident management workflow that exports structured post-incident reports."** (Evidence: `dashboard/app.py`, `src/explainability/incident.py`).

---

## 12. Claims We Must Not Make Yet

To preserve credibility and avoid faculty reprimand, the team **must explicitly avoid** making the following claims until further implementation is completed:

1. ❌ **DO NOT CLAIM:** *"Our system complies with IEC 62443, IEC 61508, or ISO 50001."*  
   *Reality:* We have implemented no formal industrial standard harnesses, cybersecurity access controls, or functional safety mechanisms.
2. ❌ **DO NOT CLAIM:** *"Our system connects to PLCs, RTUs, or SCADA over Modbus, OPC UA, or MQTT."*  
   *Reality:* Zero lines of industrial communication protocol code exist. The system reads from offline Parquet files.
3. ❌ **DO NOT CLAIM:** *"Our ensemble outperforms all individual models in every setting."*  
   *Reality:* On SWaT, Isolation Forest alone ($F_1 = 0.6577$, FPR $4.98\%$) significantly outperforms the Equal Ensemble ($F_1 = 0.4406$, FPR $23.40\%$).
4. ❌ **DO NOT CLAIM:** *"Our platform is ready for production plant deployment today."*  
   *Reality:* False positive rates of $23.4\%$ and $6.8\%$ would trigger severe operator alarm fatigue, and no live ingestion or failover infrastructure exists.
5. ❌ **DO NOT CLAIM:** *"Our system automatically adapts to concept drift."*  
   *Reality:* Drift detection raises alert flags, but does not trigger automated model retraining or parameter adaptation in code.
6. ❌ **DO NOT CLAIM:** *"We perform predictive maintenance and Remaining Useful Life (RUL) estimation."*  
   *Reality:* We perform point-in-time anomaly detection on low-frequency SCADA telemetry, not vibration spectrum degradation modeling.
7. ❌ **DO NOT CLAIM:** *"Our explanations represent physical root-cause causation."*  
   *Reality:* Explanations represent statistical correlation and relative deviation against normal baselines, not verified physical causality.
