# Data Directory Guide — INDRA-IIoT

This directory manages three data pipelines in INDRA-IIoT:
1. **Synthetic Industrial Process (`data/raw/synthetic/`)** — generated locally from code.
2. **SWaT (`data/raw/swat/`, `data/processed/swat/`)** — Secure Water Treatment benchmark.
3. **WaDi.A2 (`data/raw/wadi/`, `data/processed/wadi/`)** — Water Distribution benchmark.

---

## 1. Benchmark Dataset Purposes

### SWaT (Secure Water Treatment)
- **Purpose:** Evaluate unsupervised cyber-physical anomaly detection across a 6-stage physical water purification testbed (raw water inflow, chemical dosing, ultrafiltration, dechlorination/UV, reverse osmosis, backwash/recycling).
- **Scale in INDRA-IIoT:** 495,000 normal rows (1 Hz, 70/30 chronological train/validation split) and 449,919 attack evaluation rows across 51 raw channels (**40 active channels** after dropping 11 zero-variance channels determined strictly on Train Normal).

### WaDi.A2 (Water Distribution)
- **Purpose:** Evaluate multi-stage anomaly detection and sensor-actuator consistency monitoring across a scale-down municipal water distribution grid (intake, elevated reservoirs, consumer demand loops, leak lines).
- **Scale in INDRA-IIoT:** 784,571 normal rows (70/30 chronological train/validation split) and 172,801 attack evaluation rows across 127 raw candidate channels (**93 active channels** after dropping 4 always-missing and 30 zero-variance channels determined strictly on Train Normal).

---

## 2. Official Acquisition & Redistribution Restrictions

> **IMPORTANT — Proprietary Data-Use Agreement (DUA):**
> SWaT and WaDi.A2 are proprietary datasets owned and distributed by **iTrust, Centre for Research in Cyber Security, Singapore University of Technology and Design (SUTD)**.
>
> - **How to obtain:** Request official access directly through the [iTrust SUTD Dataset Portal](https://itrust.sutd.edu.sg/itrust-labs_datasets/).
> - **Redistribution prohibited:** This public GitHub repository **does not include** raw archives (`*.zip`, `*.xlsx`, `*.csv`, `*.pdf`), processed Parquet telemetry (`data/processed/**`), record-level score streams (`results/**/scores.parquet`), attack timestamps/metadata, or dataset-derived sensor baselines.
> - **Git exclusion:** All raw and processed SWaT/WaDi files are strictly excluded via `.gitignore`. Never commit proprietary SUTD data or derived record-level exports to public repositories.

---

## 3. Expected Directory Structure & File Naming Conventions

Place obtained archives or extracted files according to `configs/swat.yaml`, `configs/wadi.yaml`, and `scripts/convert_raw_to_parquet.py`:

```text
INDRA-IIoT/
├── OneDrive_3_10-3-2026.zip              # Optional SWaT raw archive path (configs/swat.yaml)
│   └── Physical/
│       ├── SWaT_Dataset_Normal_v1.xlsx
│       ├── SWaT_Dataset_Attack_v0.xlsx
│       └── ../List_of_attacks_Final.xlsx
├── OneDrive_2026-10-03.zip               # Optional WaDi raw archive path (configs/wadi.yaml)
│   └── WADI.A2_19 Nov 2019/
│       ├── WADI_14days_new.csv
│       ├── WADI_attackdataLABLE.csv
│       └── table_WADI.pdf
└── data/
    ├── raw/
    │   ├── swat/                         # Gitignored raw SWaT placement (optional)
    │   ├── wadi/                         # Gitignored raw WaDi placement (optional)
    │   └── synthetic/                    # Generated locally (gitignored)
    │       ├── synthetic_dataset.parquet
    │       ├── anomaly_events.csv
    │       └── generation_metadata.json
    └── processed/                        # Gitignored Parquet outputs
        ├── swat/
        │   ├── normal.parquet
        │   ├── attack.parquet
        │   └── attack_metadata.json
        └── wadi/
            ├── normal.parquet
            ├── attack.parquet
            └── attack_metadata.json
```

If your downloaded SUTD archives have different filenames, update `swat.raw_archive` in `configs/swat.yaml` or `wadi.raw_archive` in `configs/wadi.yaml` before running conversion.

---

## 4. Synthetic Data Generation (Fully Open & Reproducible)

Generate the deterministic 8-train synthetic industrial dataset (`seed=42`, configurable in `configs/synthetic.yaml`):

```bash
python -m src.data.generator.generate --config configs/default.yaml configs/synthetic.yaml --out data/raw/synthetic/
```

**Expected generated artifacts (`data/raw/synthetic/`):**
- `synthetic_dataset.parquet` — Time-series telemetry with `is_anomaly`, `anomaly_type`, and `anomaly_id` ground-truth columns (strictly separated from training features via `src/data/validation/schema.py`).
- `anomaly_events.csv` — Event catalog with type, affected sensors, severity, and timestamps.
- `generation_metadata.json` — Seed, row/column counts, anomaly fraction, and schema validation status.

Optional EDA summary generation (`reports/eda_synthetic/`):

```bash
python -m scripts.eda_report --data data/raw/synthetic/synthetic_dataset.parquet --events data/raw/synthetic/anomaly_events.csv --out reports/eda_synthetic/
```

---

## 5. Raw-to-Parquet Conversion & Benchmark Training Procedure

Once you have placed the official SUTD SWaT and WaDi archives and configured `configs/swat.yaml` / `configs/wadi.yaml`:

1. **Convert raw Excel/CSV/PDF archives to Snappy-compressed Parquet:**
   ```bash
   python scripts/convert_raw_to_parquet.py
   ```
   *Produces:* `data/processed/swat/{normal,attack}.parquet`, `data/processed/swat/attack_metadata.json`, `data/processed/wadi/{normal,attack}.parquet`, and `data/processed/wadi/attack_metadata.json`.

2. **Train and evaluate SWaT and WaDi benchmarks (zero label leakage):**
   ```bash
   python scripts/train_swat.py
   python scripts/compute_swat_baselines.py
   python scripts/train_wadi.py
   ```
   *Produces (under `results/swat/` and `results/wadi/`):* `scores.parquet`, `model_metrics.{csv,json}`, `confusion_matrices.json`, `scenario_eval.csv`, `sensor_baselines.json`, `training_config.json`, `run_summary.md` (and WaDi `data_audit.{json,md}`, `feature_manifest.json`).

3. **Run Phase 6 ensemble & persistence filter experiments and verify integrity:**
   ```bash
   python scripts/experiment_phase6.py
   python scripts/verify_benchmark_integrity.py
   ```
