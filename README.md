# INDRA-IIoT

**Intelligent Networked Detection & Resilient Analytics for Industrial IoT**

INDRA-IIoT learns patterns in normal water-system telemetry and flags unusual readings. Explore a simulated treatment process in Streamlit, compare four unsupervised detectors on SWaT and WaDi.A2, and investigate which sensors contributed to an alert.

[Quick start](#quick-start) · [Architecture](#system-architecture) · [Results](#benchmark-results) · [Reproducibility](docs/reproducibility.md) · [Limitations](docs/known_limitations.md)

## Quick start

The **Interactive Process Simulator** fits its baseline in memory. You can try it without downloading datasets or trained weights. The project targets Python 3.10 or later. The reported Windows test run used Python 3.12.

```sh
git clone https://github.com/n-a-n-d-a-n/INDRA-IIoT.git
cd INDRA-IIoT
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS or Linux. Then run these commands from the project root.

```sh
python -m pip install -r requirements.txt
python -m streamlit run dashboard/app.py
```

Open [localhost:8501](http://localhost:8501) or the address Streamlit prints.

### First run without datasets

1. Choose **Interactive Process Simulator** in the sidebar. Click **Step (1s)** and check that the simulation clock advances.
2. Note the tank level, pump flow and pressure. Click **Step (5s)** to compare readings over a longer interval.
3. Change one simulated control, advance the clock again and inspect the readings alongside the detector scores. A change in a reading alone does not establish a fault.
4. Select **Reset Sim** to return to the baseline. To explore the separate input validation demo, select **Telemetry Protocol Stream**.

| What you want to do | What you need |
| --- | --- |
| Run the simulator or local telemetry demo | Installed dependencies |
| Compare model metrics | Aggregate results included in this repository |
| Explore the Synthetic Demo | [Generate synthetic data](#generate-synthetic-data-and-train) |
| Replay historical traces or investigate individual incidents | Authorized [SWaT and WaDi.A2 data](data/README.md), processed telemetry and locally generated scores |

## System architecture

```mermaid
flowchart TD
    A["Authorized SWaT and WaDi.A2 data"] --> B["Offline preprocessing and calibration"]
    S["Synthetic data generator"] --> B
    B --> C["Four detectors and ensemble"]
    C --> D["Metrics and local score files"]
    L["Hydraulic simulator"] --> M["Three online detectors and process checks"]
    T["Local telemetry input"] --> V["Schema and timestamp validation"]
    D --> UI["Streamlit dashboard"]
    M --> UI
    V --> UI
```

The [offline pipeline](src/training/train.py) uses Isolation Forest, DBSCAN, a PyTorch autoencoder and a Gaussian mixture model (GMM). The benchmark scripts fit models on normal observations and reserve attack labels for evaluation. The [live detector](src/simulation/online_detector.py) fits Isolation Forest, the autoencoder and GMM on simulated baseline data. The online and offline results answer different questions.

[Detailed architecture and sequence diagrams](docs/architecture.md) · [Model guide](models/README.md) · [Benchmark demo guide](docs/dashboard_demo_guide.md)

### From alerts to investigation

The dashboard supports incident review, sensor-level explanations and Markdown report export. The drift module includes ADWIN, Page-Hinkley and Kolmogorov–Smirnov checks. The shadow adaptation workflow supports operator approval and rollback. The telemetry demo uses a local JSON stream on `127.0.0.1:9099`.

## Benchmark results

**How many events can a model catch without overwhelming the operator with false alarms?** The answer depends on the dataset and decision threshold.

- **SWaT** — Isolation Forest had the highest F1 among the six runs below (0.6577). The autoencoder caught 32 of 35 events but flagged 76% of normal test observations.
- **WaDi.A2** — The weighted ensemble detected all 14 events, but its false-positive rate was 62.62%. The equal ensemble detected 9 of 14 events with a 6.84% false-positive rate and had the highest F1 (0.2680).

Event coverage counts contiguous events with a detection. Recall measures the fraction of labeled anomalous observations detected. FPR measures the fraction of normal observations flagged. These figures describe the recorded benchmark runs, not live plant performance.

| Dataset | Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Test FPR | Events |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SWaT | Isolation Forest | 0.8298 | 0.5183 | 0.6490 | 0.6666 | 0.6577 | 0.0498 | 18/35 |
| SWaT | DBSCAN | 0.4967 | 0.1210 | 0.0513 | 0.0042 | 0.0078 | 0.0108 | 4/35 |
| SWaT | Autoencoder | 0.5948 | 0.1464 | 0.1471 | 0.9489 | 0.2546 | 0.7600 | 32/35 |
| SWaT | GMM | 0.5000 | 0.1213 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0/35 |
| SWaT | Equal ensemble | 0.8332 | 0.5002 | 0.3100 | 0.7615 | 0.4406 | 0.2340 | 24/35 |
| SWaT | Weighted ensemble | 0.8346 | 0.5233 | 0.1699 | 0.9031 | 0.2860 | 0.6091 | 32/35 |
| WaDi.A2 | Isolation Forest | 0.7551 | 0.1703 | 0.2407 | 0.1264 | 0.1658 | 0.0244 | 6/14 |
| WaDi.A2 | DBSCAN | 0.5238 | 0.0585 | 0.0540 | 0.5229 | 0.0978 | 0.5616 | 12/14 |
| WaDi.A2 | Autoencoder | 0.5429 | 0.0616 | 0.0594 | 0.5792 | 0.1078 | 0.5618 | 12/14 |
| WaDi.A2 | GMM | 0.5172 | 0.0594 | 0.0585 | 0.5703 | 0.1061 | 0.5623 | 11/14 |
| WaDi.A2 | Equal ensemble | 0.6358 | 0.1435 | 0.2269 | 0.3275 | 0.2680 | 0.0684 | 9/14 |
| WaDi.A2 | Weighted ensemble | 0.6765 | 0.1619 | 0.0663 | 0.7256 | 0.1215 | 0.6262 | 14/14 |

Sources include the [SWaT metrics](results/swat/model_metrics.json), [WaDi.A2 metrics](results/wadi/model_metrics.json), [weighted ensemble experiment](results/experiments/ensemble_weighted_v1/ensemble_experiment_results.json) and [verification manifest](results/reproducibility_manifest.json). The SWaT evaluation covers 449,919 rows and 40 active features. WaDi.A2 covers 172,801 rows and 93 active features.

## Generate synthetic data and train

Run from the repository root. These commands generate local artifacts for the synthetic workflow. The [benchmark instructions](docs/reproducibility.md) cover the separate steps for authorized data.

```bash
python -m src.data.generator.generate --config configs/default.yaml configs/synthetic.yaml --out data/raw/synthetic/
python -m src.training.train --config configs/default.yaml configs/synthetic.yaml --out models/synthetic/
python -m scripts.eda_report --data data/raw/synthetic/synthetic_dataset.parquet --events data/raw/synthetic/anomaly_events.csv --out reports/eda_synthetic/
```

## Run tests

```sh
python -m pytest tests/ -q -rs
python -m pytest -m unit -q
python -m pytest -m "swat or wadi or benchmark" -v -rs
```

The reported initial release checks at [46a19c8](https://github.com/n-a-n-d-a-n/INDRA-IIoT/commit/46a19c8bc7ad0e51b61c8ec3fb47e05f3e6497e7) used two environments.

| Environment | Passed | Skipped | Failed |
| --- | ---: | ---: | ---: |
| Public clone without local data or weights | 71 | 57 | 0 |
| Full workspace with datasets and artifacts | 128 | 0 | 0 |

Use `-rs` to see each missing prerequisite. With locally regenerated benchmark files, run `python scripts/verify_benchmark_integrity.py` to compare the calculated results with the saved summaries.

## Explore the code

| Area | Entry points |
| --- | --- |
| Streamlit and simulation | [Dashboard](dashboard/app.py) · [Simulator](src/simulation/live_simulator.py) · [Telemetry adapter](src/telemetry/adapter.py) |
| Data and training | [Configurations](configs/) · [Data processing](src/preprocessing/) · [Training notebook](INDRA-IIoT_Training.ipynb) |
| Detection and interpretation | [Models](src/models/) · [Ensemble](src/ensemble/) · [Process checks](src/features/process_monitor.py) · [Drift](src/drift/) · [Explainability](src/explainability/) |
| Evaluation | [SWaT training](scripts/train_swat.py) · [WaDi training](scripts/train_wadi.py) · [Tests](tests/) |

## Team and scope

The [team contributions](team_contributions.html) for this academic machine learning project span five areas.

- **Member 1:** Backend / Core IIoT Simulation, Configuration & Containerization
- **Member 2:** IoT Sensor Acquisition, Data Loaders, Schema Validation & Robustness Testing
- **Member 3:** AI/ML Detectors, Preprocessing, Feature Engineering, Ensemble & Drift Monitoring
- **Member 4:** Streamlit SCADA Frontend Dashboard & Evidence-Based Explainability
- **Member 5:** Integration, Automated Pytest Suite, Experimentation & Technical Documentation

**Scope Notice:** INDRA-IIoT is an academic research and simulation prototype. It does not connect to physical PLCs or industrial fieldbuses (Modbus TCP, OPC UA, PROFINET) and holds no formal IEC 62443, IEC 61508, or ISO 50001 certification.
