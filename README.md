# INDRA-IIoT

**Intelligent Networked Detection & Resilient Analytics for Industrial IoT**

*Zero-Leakage Multi-Model Unsupervised Anomaly Detection, Cyber-Physical Invariant Monitoring, and Interactive Hydraulic Digital Twin for Industrial Control Systems.*

> **Repository Scope (Lightweight Source Distribution):** This public repository contains all source code, dashboard views, configurations, tests, technical documentation, and aggregate benchmark summaries. Proprietary SUTD SWaT/WaDi.A2 datasets, record-level score streams, and large serialized model weights are excluded via `.gitignore` and can be reproduced locally following [`data/README.md`](data/README.md) and [`docs/reproducibility.md`](docs/reproducibility.md).

---

## 1. Problem Statement & Approach

Industrial water treatment and distribution facilities generate high-dimensional, strongly correlated multivariate telemetry across pumps, motorized valves, flow transmitters, level sensors, and chemical analyzers. Static threshold alarms struggle against subtle cyber-physical attacks (e.g., sensor spoofing, gradual drift, coordinated actuator tampering), while supervised classifiers are impractical because labeled industrial attack data is scarce and retrospective.

**INDRA-IIoT** enforces a **strict zero-leakage unsupervised pipeline**:
1. Models train **only on normal operational telemetry** (`assert_no_label_leakage()`), reserving attack labels strictly for post-hoc evaluation.
2. Four complementary detectors (**Isolation Forest**, **DBSCAN**, **PyTorch Autoencoder**, **GMM**) are normalized on validation-normal data and combined via ensemble voting and temporal persistence filtering.
3. A **Process Consistency Monitor** (`src/features/process_monitor.py`) enforces physical actuator-sensor coupling invariants to catch stealthy spoofing attacks.
4. A **Phase 8 Stateful Hydraulic Digital Twin** (`src/simulation/`) provides live pump/valve control, physical and cyber fault injection, and real-time multi-model inference inside the Streamlit dashboard.

---

## 2. Key Capabilities

- **4 Unsupervised Detectors (`src/models/`):** Isolation Forest, PCA+DBSCAN, PyTorch MLP Autoencoder, and Gaussian Mixture Model behind a unified `BaseAnomalyDetector` API and `IndustrialModelBundle` persistence layer.
- **Ensemble & Calibration (`src/ensemble/`):** Percentile (`p1`–`p99`) / robust-scale score normalization, equal & stability-weighted fusion, empirical 99th-percentile & adaptive thresholds, and temporal persistence filtering.
- **Cyber-Physical Consistency (`src/features/process_monitor.py`):** Detects pump-flow disconnects, valve throttling anomalies, and tank rate-of-change violations.
- **Interactive Digital Twin (`src/simulation/`):** 2-train lumped mass-balance simulator (`LiveIndustrialSimulator`), decoupled mechanical/cyber fault injector (`FaultInjector`), and real-time scoring (`OnlineAnomalyDetector`).
- **Drift & Safe Adaptation (`src/drift/`):** ADWIN, Page-Hinkley, and KS drift detection paired with `ShadowAdaptationManager` requiring explicit operator approval and supporting rollback.
- **Forensic Explainability & Incident Lifecycle (`src/explainability/`):** Baseline deviation attribution and `NEW -> ACKNOWLEDGED -> REVIEW -> RESOLVED` incident workflows with Markdown audit report export.
- **Telemetry Ingestion Sandbox (`src/telemetry/adapter.py`):** Schema validation, monotonic timestamp quarantine, bounded circular buffering, and localhost TCP socket listener (`127.0.0.1:9099`).

---

## 3. Repository Structure

```text
INDRA-IIoT/
├── configs/                # YAML configs (default, synthetic, swat, wadi)
├── dashboard/              # Streamlit UI (app.py, simulation_view.py, swat_views.py, wadi_views.py)
├── data/                   # Data README + .gitkeep placeholders (proprietary/generated data gitignored)
├── docs/                   # Architecture, reproducibility, and phase technical reports
├── models/                 # Model README + .gitkeep placeholder (serialized weights gitignored)
├── results/                # Lightweight aggregate metrics, confusion matrices, and manifest
├── scripts/                # Parquet conversion, SWaT/WaDi training, Phase 6 experiments, verifier
├── src/                    # Core ML, simulation, ensemble, explainability, drift, telemetry modules
├── tests/                  # Automated Pytest suite (19 test modules)
├── INDRA-IIoT_Training.ipynb
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```

---

## 4. Quick Start

### Installation
```bash
git clone https://github.com/n-a-n-d-a-n/INDRA-IIoT.git
cd INDRA-IIoT
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -r requirements.txt
```

### Launch the Interactive Dashboard
```bash
python -m streamlit run dashboard/app.py
```
Open `http://localhost:8501`.

### Feature & Mode Availability After Cloning

| Capability / Mode | Works Immediately After Clone? | Prerequisite Required |
| :--- | :---: | :--- |
| **🎮 Interactive Process Simulator** | **Yes** | None (`OnlineAnomalyDetector` fits baseline in memory) |
| **⚡ Telemetry Protocol Stream** | **Yes** | None (local loopback TCP port `9099` / packet injector) |
| **📋 SWaT & WaDi Model Intelligence / System Overviews** | **Yes** | None (reads retained aggregate metrics in `results/*/model_metrics.json`) |
| **🧪 Synthetic Demo** | **Partial** | Requires running `python -m src.data.generator.generate` (`Synthetic Demo` shows setup notice until generated) |
| **Offline Synthetic Model Checkpoints** | **No** | Requires running `python -m src.training.train` (`models/synthetic/`) |
| **🏭 Real SWaT / 💧 WaDi Timelines, Replay, Investigation & Sensor Explorer** | **No** | Requires authorized SUTD iTrust archives + `scripts/convert_raw_to_parquet.py` + `scripts/train_swat.py` / `train_wadi.py` (pages display setup guidance when absent) |

### Generate Synthetic Data & Train Models Locally
```bash
python -m src.data.generator.generate --config configs/default.yaml configs/synthetic.yaml --out data/raw/synthetic/
python -m src.training.train --config configs/default.yaml configs/synthetic.yaml --out models/synthetic/
python -m scripts.eda_report --data data/raw/synthetic/synthetic_dataset.parquet --events data/raw/synthetic/anomaly_events.csv --out reports/eda_synthetic/
```

### Run Tests
```bash
# 1. Complete test suite (runs all available tests; skips SWaT/WaDi/generated tests when local artifacts are absent)
python -m pytest tests/ -q

# 2. Dataset-independent test suite (unit, digital twin, fault injection, telemetry, missing-data UX)
python -m pytest -m unit -v

# 3. Benchmark & real-testbed integration tests (requires local SWaT/WaDi Parquet & scores)
python -m pytest -m "swat or wadi or benchmark" -v

# 4. Show explicit skip reasons for any unavailable dataset prerequisites
python -m pytest tests/ -rs -v
```
> **Verification Status:** On the complete local workspace with SUTD benchmark artifacts present, all tests execute without skips (`128/128` passing including Phase 3 missing-data regression tests) and `python scripts/verify_benchmark_integrity.py` passes with exact metric parity. On a clean public clone without proprietary SUTD data, dataset-dependent tests skip with explicit instructions while all dataset-independent unit/simulation tests pass (`docs/reproducibility.md`).

---

## 5. Verified Benchmark Summary

Summary metrics reproduced from `results/reproducibility_manifest.json` and `results/experiments/ensemble_weighted_v1/ensemble_experiment_results.json`:

| Benchmark | Model / Pipeline | ROC-AUC | PR-AUC | Precision | Recall | F1 | Test FPR | Contiguous Events |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SWaT** (449,919 rows, 40 ch) | Isolation Forest | 0.8298 | 0.5183 | 0.6490 | 0.6666 | **0.6577** | 0.0498 | 18 / 35 |
| **SWaT** | Autoencoder | 0.5948 | 0.1464 | 0.1471 | **0.9489** | 0.2546 | 0.7600 | 32 / 35 |
| **SWaT** | Equal Ensemble ($\tau=0.4533$) | 0.8332 | 0.5002 | 0.3100 | 0.7615 | 0.4406 | 0.2340 | 24 / 35 |
| **SWaT** | Stability-Weighted (Exp. v1) | **0.8346** | **0.5233** | 0.1699 | 0.9031 | 0.2860 | 0.6091 | 32 / 35 |
| **WaDi.A2** (172,801 rows, 93 ch) | Isolation Forest | **0.7551** | **0.1703** | **0.2407** | 0.1264 | 0.1658 | **0.0244** | 6 / 14 |
| **WaDi.A2** | Equal Ensemble ($\tau=0.9429$) | 0.6358 | 0.1435 | 0.2269 | 0.3275 | **0.2680** | 0.0684 | 9 / 14 |
| **WaDi.A2** | Stability-Weighted (Exp. v1) | 0.6765 | 0.1619 | 0.0663 | **0.7256** | 0.1215 | 0.6262 | **14 / 14** |

---

## 6. Documentation Index

- [`docs/architecture.md`](docs/architecture.md) — System architecture, Mermaid diagrams, and pipeline boundaries
- [`docs/reproducibility.md`](docs/reproducibility.md) — Clean setup, regeneration steps, and verified metric tables
- [`data/README.md`](data/README.md) — Dataset acquisition, DUA restrictions, and Parquet conversion
- [`models/README.md`](models/README.md) — Model architectures, serialization, and offline vs. online differences
- [`docs/known_limitations.md`](docs/known_limitations.md) — Honest technical scope and industrial readiness boundaries
- [`docs/dashboard_demo_guide.md`](docs/dashboard_demo_guide.md) — Guided demonstration walkthrough

---

## 7. Team Attribution & Scope Notice

Developed as an Academic Machine Learning Course Project with modular team responsibilities (also visualized in [`team_contributions.html`](team_contributions.html)):
- **Member 1:** Backend / Core IIoT Simulation, Configuration & Containerization
- **Member 2:** IoT Sensor Acquisition, Data Loaders, Schema Validation & Robustness Testing
- **Member 3:** AI/ML Detectors, Preprocessing, Feature Engineering, Ensemble & Drift Monitoring
- **Member 4:** Streamlit SCADA Frontend Dashboard & Evidence-Based Explainability
- **Member 5:** Integration, Automated Pytest Suite, Experimentation & Technical Documentation

**Scope Notice:** INDRA-IIoT is an academic research and simulation prototype. It does not connect to physical PLCs or industrial fieldbuses (Modbus TCP, OPC UA, PROFINET) and holds no formal IEC 62443, IEC 61508, or ISO 50001 certification.
