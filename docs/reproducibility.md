# INDRA-IIoT Reproducibility & Verification Guide

This guide documents how to set up a clean environment, regenerate open synthetic assets, reproduce benchmark metrics (when authorized SUTD data is supplied), and verify system integrity.

---

## 1. Environment & Dependency Notes

- **Python Version:** Tested on Python 3.12.10 (Windows) and configured for `>=3.10` in `pyproject.toml` (`python:3.11-slim` in `Dockerfile`).
- **Dependencies:** Install from `requirements.txt`:
  ```bash
  python -m venv .venv
  # Windows PowerShell: .venv\Scripts\Activate.ps1
  # Linux / macOS:      source .venv/bin/activate
  pip install -r requirements.txt
  ```
- **Dependency Consistency Findings (Phase 2 Audit):**
  - `joblib>=1.3`, `openpyxl>=3.1`, `pypdf>=4.0`, and `tabulate>=0.9` were added to `requirements.txt` because they are directly required by `src/models/`, `scripts/convert_raw_to_parquet.py`, and `DataFrame.to_markdown()` in `scripts/train_swat.py` / `scripts/train_wadi.py`.
  - `pyproject.toml` defines project metadata and `[tool.pytest.ini_options]` (`pythonpath = ["."]`), not dependency pins; always install via `requirements.txt`.
  - `river>=0.19` is optional at runtime: if unavailable, `src/drift/detection.py` uses built-in ADWIN, Page-Hinkley, and Kolmogorov-Smirnov fallback detectors.
  - `Dockerfile` copies `.` directly; `run_indra.bat` and `run_indra.ps1` target Windows `.venv\Scripts\` paths specifically.

---

## 2. Deterministic Seeding

All data generation, preprocessing, and model training modules call `set_global_seed(42)` (`src/utils/seeding.py`, configured via `project.random_seed: 42` in `configs/default.yaml`), setting Python `random`, NumPy, `PYTHONHASHSEED`, and PyTorch seeds.

---

## 3. Reproducing Open Workflows (Zero Proprietary Data Required)

### 3.1 Run the Automated Test Suite
```bash
# Complete test suite
python -m pytest tests/ -q

# Dataset-independent unit & digital twin tests only
python -m pytest -m unit -v

# Benchmark & SWaT/WaDi integration tests
python -m pytest -m "swat or wadi or benchmark" -v

# Display explicit skip reasons when optional/proprietary artifacts are absent
python -m pytest tests/ -rs -v
```
- **Full Local Workspace (with SUTD SWaT/WaDi & Synthetic artifacts):** All tests run with zero skips.
- **Clean Public Clone (without SUTD datasets):** Dataset-independent unit, simulation, fault-injection, telemetry, and dashboard missing-data tests pass, while SWaT/WaDi/generated-artifact tests skip cleanly with explicit prerequisite notices.

### 3.2 Launch the Dashboard (Interactive Digital Twin & Protocol Stream)
```bash
python -m streamlit run dashboard/app.py
```
- **Works out-of-the-box without external datasets:**
  - `🎮 Interactive Process Simulator` (fits `OnlineAnomalyDetector` baseline in memory from deterministic simulation runs).
  - `⚡ Telemetry Protocol Stream` (tests schema validation, malformed rejection, and out-of-order quarantine).

### 3.3 Regenerate Synthetic Data, Models & EDA Reports
```bash
# 1. Generate synthetic dataset (configs/synthetic.yaml sets duration="48h", n_trains=8, seed=42)
python -m src.data.generator.generate --config configs/default.yaml configs/synthetic.yaml --out data/raw/synthetic/

# 2. Train all 4 detectors + ensemble on synthetic data
python -m src.training.train --config configs/default.yaml configs/synthetic.yaml --out models/synthetic/

# 3. Generate EDA plots and summary stats
python -m scripts.eda_report --data data/raw/synthetic/synthetic_dataset.parquet --events data/raw/synthetic/anomaly_events.csv --out reports/eda_synthetic/
```
Once step 1 completes, the **🧪 Synthetic Demo** mode in Streamlit loads `data/raw/synthetic/synthetic_dataset.parquet` and `anomaly_events.csv`.

---

## 4. Reproducing Real SWaT & WaDi.A2 Benchmarks (Authorized Users Only)

After acquiring SWaT and WaDi.A2 archives from iTrust (SUTD) per `data/README.md`:

```bash
# 1. Convert raw Excel/CSV/PDF archives into Snappy Parquet
python scripts/convert_raw_to_parquet.py

# 2. Train & evaluate SWaT and WaDi pipelines (70% train normal / 30% val normal / 100% attack eval)
python scripts/train_swat.py
python scripts/compute_swat_baselines.py
python scripts/train_wadi.py

# 3. Run Phase 6 ensemble weighting & persistence filter experiments
python scripts/experiment_phase6.py

# 4. Verify mathematical parity of all saved metrics against raw score streams
python scripts/verify_benchmark_integrity.py
```

---

## 5. Verified Benchmark Metrics (Authoritative Baseline)

The aggregate metrics below are preserved in `results/reproducibility_manifest.json`, `results/swat/model_metrics.json`, `results/wadi/model_metrics.json`, and `results/experiments/` (verified via `scripts/verify_benchmark_integrity.py` against the local benchmark run):

### 5.1 SWaT Benchmark (449,919 Evaluation Rows, 54,584 Anomalies, 40 Active Channels, 35 Contiguous Attack Blocks)

| Model / Variant | ROC-AUC | PR-AUC | Precision | Recall | F1 | Test FPR | Events (35) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Isolation Forest | 0.8298 | 0.5183 | 0.6490 | 0.6666 | 0.6577 | 0.0498 | 18 / 35 |
| DBSCAN | 0.4967 | 0.1210 | 0.0513 | 0.0042 | 0.0078 | 0.0108 | 4 / 35 |
| Autoencoder | 0.5948 | 0.1464 | 0.1471 | 0.9489 | 0.2546 | 0.7600 | 32 / 35 |
| GMM | 0.5000 | 0.1213 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 / 35 |
| Equal Ensemble ($\tau = 0.4533$) | 0.8332 | 0.5002 | 0.3100 | 0.7615 | 0.4406 | 0.2340 | 24 / 35 |
| Stability-Weighted Ensemble (Exp. v1) | 0.8346 | 0.5233 | 0.1699 | 0.9031 | 0.2860 | 0.6091 | 32 / 35 |

### 5.2 WaDi.A2 Benchmark (172,801 Evaluation Rows, 9,977 Anomalies, 93 Active Channels, 14 Contiguous Attack Blocks)

| Model / Variant | ROC-AUC | PR-AUC | Precision | Recall | F1 | Test FPR | Events (14) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Isolation Forest | 0.7551 | 0.1703 | 0.2407 | 0.1264 | 0.1658 | 0.0244 | 6 / 14 |
| DBSCAN | 0.5238 | 0.0585 | 0.0540 | 0.5229 | 0.0978 | 0.5616 | 12 / 14 |
| Autoencoder | 0.5429 | 0.0616 | 0.0594 | 0.5792 | 0.1078 | 0.5618 | 12 / 14 |
| GMM | 0.5172 | 0.0594 | 0.0585 | 0.5703 | 0.1061 | 0.5623 | 11 / 14 |
| Equal Ensemble ($\tau = 0.9429$) | 0.6358 | 0.1435 | 0.2269 | 0.3275 | 0.2680 | 0.0684 | 9 / 14 |
| Stability-Weighted Ensemble (Exp. v1) | 0.6765 | 0.1619 | 0.0663 | 0.7256 | 0.1215 | 0.6262 | 14 / 14 |

### 5.3 Phase 6 Temporal Persistence Filtering (`results/experiments/temporal_filter_v1/temporal_filter_results.json`)

| Benchmark | Configuration (`w`, `k`) | False Positives | FP Reduction | Precision | Recall | F1 | Events |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SWaT** | `raw_unfiltered` (1, 1) | 92,512 | 0.00% | 0.3100 | 0.7615 | 0.4406 | 24 / 35 |
| **SWaT** | `persistence_15s` (15, 10) | 88,939 | 3.86% | 0.3174 | 0.7575 | 0.4473 | 22 / 35 |
| **WaDi.A2** | `raw_unfiltered` (1, 1) | 11,133 | 0.00% | 0.2269 | 0.3275 | 0.2680 | 9 / 14 |
| **WaDi.A2** | `persistence_10s` (10, 7) | 10,389 | 6.68% | 0.2299 | 0.3108 | 0.2643 | 8 / 14 |

> **Historical vs. Final Verified Results:**
> - `models/synthetic/evaluation_results.json` (excluded from Git) is a Phase 1 wireframe baseline (`ROC 0.5, F1 0.0`) kept locally for development continuity.
> - Authoritative SWaT/WaDi baseline and Phase 6 figures are anchored in `results/reproducibility_manifest.json`, `results/{swat,wadi}/model_metrics.json`, and `results/experiments/*/*.json`.
> - On clean public clones without proprietary SUTD datasets, SWaT/WaDi timeline, investigation, replay, and WaDi sensor explorer pages display setup instructions referencing `data/README.md` and `docs/reproducibility.md`.
