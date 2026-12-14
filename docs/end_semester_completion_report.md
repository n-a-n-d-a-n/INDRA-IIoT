# INDRA-IIoT — End-Semester Completion Report
**Intelligent Networked Detection & Resilient Analytics for Industrial IoT**
*Author: Core Engineering Team | Academic Term: End-Semester Review*

---

## 1. Executive Summary

This report documents the completion of the End-Semester engineering objectives for the **INDRA-IIoT** platform. All planned improvements across **Benchmark Integrity (Phase 5)**, **Detection Quality (Phase 6)**, and **Demonstration Workflow Integration (Phase 7)** have been implemented, tested, and verified against authoritative industrial benchmarks without violating zero-leakage or baseline integrity constraints.

### Key Milestones Achieved:
1. **Comprehensive Automated Test Coverage**: Verified automated suite covering unit, simulation, persistence, process-monitor, and benchmark integrity tests (`python -m pytest tests/ -q`).
2. **Authoritative Benchmark Integrity**: 100% exact numerical match across all 10 SWaT and WaDi baseline models, recomputed directly from raw parquet score streams and ground-truth labels (`scripts/verify_benchmark_integrity.py`).
3. **Cold-Restart Model Persistence**: `IndustrialModelBundle` (`src/models/persistence.py`) guarantees byte-level parameter and score reproducibility ($<10^{-12}$ error) across cold process restarts.
4. **Resolution of WaDi Flow-Spoofing Evasion**: `ProcessConsistencyMonitor` (`src/features/process_monitor.py`) models sensor-actuator physical coupling invariants (`RULE-WADI-01-PUMP-FLOW-DISCONNECT`) verified on synthetic physical spoofing tests (`tests/test_process_monitor.py`).
5. **Nuisance Alarm Suppression**: Configurable temporal persistence filtering (`results/experiments/temporal_filter_v1/temporal_filter_results.json`) suppresses transient false alarms (92,512 $\to$ 88,939 FP on SWaT Equal Ensemble, $-3.86\%$; 11,133 $\to$ 10,389 FP on WaDi Equal Ensemble, $-6.68\%$) at bounded confirmation latency.
6. **Controlled Drift Adaptation**: `ShadowAdaptationManager` (`src/drift/adaptation.py`) introduces isolated shadow retraining with anomaly shielding, mandatory human-in-the-loop authorization, and instant rollback.
7. **Safe Telemetry Ingestion Engine**: `TelemetryIngestionAdapter` (`src/telemetry/adapter.py`) with strict schema validation, out-of-order quarantine, and verified TCP socket streaming.

---

## 2. Master Baseline vs. Experimental Metrics

> **Reconciliation Note:** Earlier narrative drafts cited preliminary Phase 6 estimates (e.g., 67,552 baseline FP and 76.2% FP reduction). The tables below strictly report the authoritative values verified in `results/reproducibility_manifest.json`, `results/experiments/ensemble_weighted_v1/ensemble_experiment_results.json`, and `results/experiments/temporal_filter_v1/temporal_filter_results.json`.

### 2.1 Secure Water Treatment (SWaT) Benchmark
*Evaluation Set: 449,919 test rows (1Hz SCADA telemetry), 54,584 true attack rows (12.13% anomaly fraction), 35 contiguous attack blocks, 31 cataloged physical scenarios.*

| Model / Pipeline Configuration | Precision | Recall | F1-Score | ROC-AUC | Test FPR | Block Coverage (35) | Median Delay |
|---|---|---|---|---|---|---|---|
| **Original Isolation Forest (Baseline)** | **0.6490** | 0.6666 | **0.6577** | 0.8298 | **0.0498** | 18 / 35 (51.4%) | 57.5s |
| **Original DBSCAN (Baseline)** | 0.0513 | 0.0042 | 0.0078 | 0.4967 | 0.0108 | 4 / 35 (11.4%) | 392.0s |
| **Original Autoencoder (Baseline)** | 0.1471 | **0.9489** | 0.2546 | 0.5948 | 0.7600 | 32 / 35 (91.4%) | 0.0s |
| **Original GMM (Baseline)** | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0000 | 0 / 35 (0.0%) | — |
| **Original Equal Ensemble (Baseline, $\tau=0.4533$)** | 0.3100 | 0.7615 | 0.4406 | 0.8332 | 0.2340 | 24 / 35 (68.6%) | 4.0s |
| **Stability-Weighted Ensemble (Exp. v1, $\tau=0.55$)** | 0.1699 | 0.9031 | 0.2860 | **0.8346** | 0.6091 | 32 / 35 (91.4%) | 0.0s |
| **Equal Ensemble + Persistence ($w=3, k=3$)** | 0.3174 | 0.7578 | 0.4474 | — | 0.2250 | 24 / 35 (68.6%) | 9.5s |
| **Equal Ensemble + Persistence ($w=5, k=4$)** | 0.3162 | 0.7581 | 0.4462 | — | 0.2264 | 24 / 35 (68.6%) | 11.5s |
| **Equal Ensemble + Persistence ($w=10, k=7$)** | 0.3165 | 0.7580 | 0.4466 | — | 0.2260 | 22 / 35 (62.9%) | 10.5s |
| **Equal Ensemble + Persistence ($w=15, k=10$)** | 0.3174 | 0.7575 | 0.4473 | — | 0.2250 | 22 / 35 (62.9%) | 9.5s |

### 2.2 Water Distribution (WaDi.A2) Benchmark
*Evaluation Set: 172,801 test rows (1Hz SCADA telemetry), 9,977 true attack rows (5.77% anomaly fraction), 14 contiguous attack blocks, 14 cataloged physical scenarios.*

| Model / Pipeline Configuration | Precision | Recall | F1-Score | ROC-AUC | Test FPR | Block Coverage (14) | Median Delay |
|---|---|---|---|---|---|---|---|
| **Original Isolation Forest (Baseline)** | **0.2407** | 0.1264 | 0.1658 | **0.7551** | **0.0244** | 6 / 14 (42.9%) | 244.5s |
| **Original DBSCAN (Baseline)** | 0.0540 | 0.5229 | 0.0978 | 0.5238 | 0.5616 | 12 / 14 (85.7%) | 0.0s |
| **Original Autoencoder (Baseline)** | 0.0594 | 0.5792 | 0.1078 | 0.5429 | 0.5618 | 12 / 14 (85.7%) | 0.0s |
| **Original GMM (Baseline)** | 0.0585 | 0.5703 | 0.1061 | 0.5172 | 0.5623 | 11 / 14 (78.6%) | 0.0s |
| **Original Equal Ensemble (Baseline, $\tau=0.9429$)** | 0.2269 | 0.3275 | 0.2680 | 0.6358 | 0.0684 | 9 / 14 (64.3%) | 22.0s |
| **Stability-Weighted Ensemble (Exp. v1, $\tau=0.55$)** | 0.0663 | **0.7256** | 0.1215 | 0.6765 | 0.6262 | **14 / 14 (100.0%)** | 0.0s |
| **Equal Ensemble + Persistence ($w=5, k=4$)** | 0.2274 | 0.3175 | 0.2650 | — | 0.0661 | 9 / 14 (64.3%) | 25.0s |
| **Equal Ensemble + Persistence ($w=10, k=7$)** | 0.2299 | 0.3108 | 0.2643 | — | 0.0638 | 8 / 14 (57.1%) | 18.5s |
| **Equal Ensemble + Persistence ($w=15, k=10$)** | 0.2336 | 0.3181 | **0.2694** | — | 0.0639 | 8 / 14 (57.1%) | 22.5s |

---

## 3. Discrepancy Reconciliation Summary

1. **SWaT Isolation Forest False-Positive Rate**:
   - Recomputed exact from raw predictions: **FPR = 4.977% (4.98%)** with TP=36,385 and FP=19,677 out of 395,335 negative rows.
2. **Attack Row Counts vs Event Block Counts**:
   - SWaT: 54,584 attack timestamps across 35 contiguous binary label blocks; 31 cataloged physical scenarios in `scenario_eval.csv`.
   - WaDi: 9,977 attack timestamps across 14 contiguous binary label blocks; 14 cataloged physical scenarios in `scenario_eval.csv`.
3. **Threshold Comparison Inequality**:
   - SWaT: Calibrated and evaluated using `score > threshold`.
   - WaDi: Calibrated and evaluated using `score >= threshold`.
   - Both behaviors are documented, audited, and strictly preserved in their respective services.

---

## 4. Cold-Start Model Persistence Verification

- **Module**: `src/models/persistence.py::IndustrialModelBundle`
- **Verification Test**: `tests/test_model_persistence.py::test_bundle_save_and_cold_start`
- **Result**: Models saved to disk, purged from memory, and reloaded into a fresh Python process reproduce predictions across 100 validation rows with $<10^{-12}$ difference (exact numerical equivalence).

---

## 5. Verification Commands

```powershell
# Run the complete test suite
python -m pytest tests/ -v

# Verify benchmark reproducibility and manifest integrity (requires local benchmark data)
python scripts/verify_benchmark_integrity.py

# Launch the interactive Streamlit dashboard
python -m streamlit run dashboard/app.py
```
