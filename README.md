# INDRA-IIoT

[![Project checks](https://github.com/n-a-n-d-a-n/INDRA-IIoT/actions/workflows/checks.yml/badge.svg)](https://github.com/n-a-n-d-a-n/INDRA-IIoT/actions/workflows/checks.yml)

**Intelligent Networked Detection & Resilient Analytics for Industrial IoT**

INDRA-IIoT is a machine learning project for monitoring water treatment and distribution systems. It learns from normal operating data, flags unusual sensor readings and helps a reviewer investigate what changed.

[Try the simulator](#quick-start) · [System architecture](#system-architecture) · [Benchmark results](#benchmark-results) · [Reproduce the experiments](docs/reproducibility.md) · [Limitations](docs/known_limitations.md)

> **First visit?** [Start with the interactive process simulator](#quick-start). It builds its own baseline in memory, so you can explore the dashboard without downloading restricted datasets or pretrained weights.

## System architecture

The [Streamlit application](dashboard/app.py) brings together three workflows. Offline experiments produce files for later review. The digital twin scores each simulation step in memory. A separate telemetry demo validates incoming records and displays the results.

```mermaid
flowchart TD
    R["SWaT and WaDi.A2"] --> B["Benchmark scripts"]
    S["Synthetic generator"] --> T["Offline training"]
    B --> F["Local scores and metrics"]
    T --> M["Saved models and evaluation"]
    F --> UI["Streamlit dashboard"]
    M --> UI
    D["Hydraulic digital twin"] --> O["Online scoring and process checks"]
    O --> UI
    P["Local JSON packets"] --> V["Validation and buffering"]
    V --> UI
    classDef source fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef view fill:#134e4a,stroke:#0f766e,color:#ffffff
    class R,S,D,P source
    class UI view
```

| Dashboard mode | What you can explore | Required inputs |
| --- | --- | --- |
| Interactive Process Simulator | Pump flow, tank level, pressure and alerts | In-memory simulation |
| Real SWaT Benchmark | Water treatment model comparisons and event replay | Included summaries for comparisons, authorized data and generated scores for replay |
| Real WaDi.A2 Benchmark | Water distribution results and incident investigation | Included summaries for comparisons, authorized data and generated scores for investigation |
| Synthetic Demo | Timelines, events and model comparisons | [Generated data and evaluation files](#generate-synthetic-data-and-train) |
| Telemetry Protocol Stream | Accepted records, rejected inputs and out-of-order timestamps | Local packet input or loopback TCP on port `9099` |

The application uses local files and in-memory state. It requires no external database or REST service. The telemetry adapter runs independently of the digital twin's scoring loop. See the [full architecture guide](docs/architecture.md) for module boundaries and data formats.

## Quick start

The project targets Python 3.10 or later. The reported Windows test run used Python 3.12.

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

## How the digital twin raises an alert

The [simulation view](dashboard/simulation_view.py) models two parallel treatment lines. It keeps the simulated process state separate from the readings visible to the detector. This lets a reviewer compare a physical change with a measurement error.

```mermaid
sequenceDiagram
    participant UI as Dashboard
    participant Sim as Simulator
    participant Obs as Sensor layer
    participant ML as Online detector
    UI->>Sim: Apply controls and advance time
    Sim->>Obs: Calculated flow, level and pressure
    Obs->>ML: Observed readings
    ML->>ML: Score readings and check process consistency
    ML-->>UI: Scores, alert reasons and sensor deviations
    UI->>UI: Update charts and history
```

The [online detector](src/simulation/online_detector.py) combines Isolation Forest, an autoencoder and a Gaussian mixture model. It raises an alert if **any one** of these conditions holds.

- The combined score reaches its threshold.
- At least two individual detectors flag the same observation.
- A [process consistency check](src/features/process_monitor.py) finds a violation, such as a running pump with no measured flow.

A sensor deviation gives the reviewer a place to start investigating. It cannot establish the cause on its own.

## Offline machine learning pipeline

The offline workflow adds DBSCAN to the three models used in the simulator. The [SWaT](scripts/train_swat.py) and [WaDi.A2](scripts/train_wadi.py) scripts split normal readings chronologically, using the first 70% for training and the remaining 30% for calibration. A separate labeled recording supplies the evaluation data.

```mermaid
flowchart TD
    N["Normal telemetry"] --> A["First 70% for training"]
    N --> B["Last 30% for calibration"]
    A --> C["Fit preprocessing and four detectors"]
    C --> D["Normalize scores and set thresholds"]
    B --> D
    D --> E["Score held-out readings"]
    H["Evaluation telemetry"] --> E
    E --> G["Compare predictions with labels"]
    L["Event labels"] --> G
    G --> Q["Metrics and event coverage"]
```

| Detector | What makes a reading unusual? | Implementation |
| --- | --- | --- |
| Isolation Forest | Random splits isolate it quickly. | [Isolation Forest](src/models/isolation_forest.py) |
| DBSCAN | It lies far from the nearest dense cluster of normal examples. | [Density scoring](src/models/dbscan.py) |
| Autoencoder | A PyTorch network trained on normal samples reconstructs it poorly. | [Autoencoder](src/models/autoencoder.py) |
| Gaussian mixture model | It has low probability under the learned operating modes. | [GMM](src/models/gmm.py) |

The [ensemble](src/ensemble/) combines normalized scores. Experiments compare equal weights with weights based on validation stability. A separate persistence experiment checks whether requiring consecutive high scores reduces short-lived alarms.

The [synthetic workflow](src/training/train.py) simulates [eight parallel treatment lines](configs/synthetic.yaml) and a [50/20/30 chronological split](configs/default.yaml) for training, validation and testing. It stores preprocessing objects, trained models and evaluation results under `models/synthetic/`.

### Investigating alerts and drift

- **Evidence.** The [explainers](src/explainability/) compare sensor readings with normal baselines and show agreement between detectors.
- **Incident review.** The [incident manager](src/explainability/incident.py) tracks each case from new through acknowledgement and review to resolution. It saves local JSON records and exports Markdown reports.
- **Model changes.** The [drift module](src/drift/) supports ADWIN, Page-Hinkley and Kolmogorov–Smirnov checks. The adaptation workflow trains a candidate separately and requires operator approval before promotion. It also supports rollback.

## Benchmark results

**How many events can a model catch without overwhelming the operator with false alarms?** The answer depends on the dataset and decision threshold.

- **SWaT** — Isolation Forest had the highest F1 among the six runs below (0.6577). The autoencoder caught 32 of 35 events but flagged 76% of normal test observations.
- **WaDi.A2** — The weighted ensemble detected all 14 events, but its false-positive rate was 62.62%. The equal ensemble detected 9 of 14 events with a 6.84% false-positive rate and had the highest F1 (0.2680).

Event coverage counts contiguous events with a detection. Recall measures the fraction of labeled anomalous observations detected. FPR measures the fraction of normal observations flagged. These figures describe the recorded benchmark runs, not live plant performance.

<details>
<summary>Compare all 12 benchmark runs</summary>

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

</details>

Sources include the [SWaT metrics](results/swat/model_metrics.json), [WaDi.A2 metrics](results/wadi/model_metrics.json), [weighted ensemble experiment](results/experiments/ensemble_weighted_v1/ensemble_experiment_results.json) and [verification manifest](results/reproducibility_manifest.json). The SWaT evaluation covers 449,919 rows and 40 active features. WaDi.A2 covers 172,801 rows and 93 active features.

## Generate synthetic data and train

Run from the repository root. These commands generate local artifacts for the synthetic workflow. The [benchmark instructions](docs/reproducibility.md) cover the separate steps for authorized data.

```bash
python -m src.data.generator.generate --config configs/default.yaml configs/synthetic.yaml --out data/raw/synthetic/
python -m src.training.train --config configs/default.yaml configs/synthetic.yaml --out models/synthetic/
python -m scripts.eda_report --data data/raw/synthetic/synthetic_dataset.parquet --events data/raw/synthetic/anomaly_events.csv --out reports/eda_synthetic/
```

## Run tests

[GitHub Actions](.github/workflows/checks.yml) runs the public suite with Python 3.12 and CPU PyTorch on Ubuntu. Start with the simulator tests if you have no benchmark files. The skip summary lists the missing local inputs for each data-dependent check.

```sh
python -m pytest tests/test_live_simulator.py tests/test_online_detector.py -q
```

For the full suite or a specific group, use these commands from the repository root.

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

## Code and documentation

[Model guide](models/README.md) · [Dataset setup](data/README.md) · [Benchmark demonstration](docs/dashboard_demo_guide.md) · [Reproducibility guide](docs/reproducibility.md)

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

INDRA-IIoT is an academic research and simulation prototype. It does not connect to physical PLCs or industrial fieldbuses (Modbus TCP, OPC UA, PROFINET) and holds no formal IEC 62443, IEC 61508, or ISO 50001 certification.
