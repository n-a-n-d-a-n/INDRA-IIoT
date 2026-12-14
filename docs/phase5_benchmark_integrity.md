# Phase 5: Benchmark Integrity, Reproducibility & Model Persistence

## 1. Executive Summary

Phase 5 addresses baseline reproducibility and persistent model artifacts for the INDRA-IIoT platform across both industrial testbeds: **SWaT** (Secure Water Treatment) and **WaDi.A2** (Water Distribution).

All original benchmark artifacts located in `results/swat/`, `results/wadi/`, and `models/synthetic/` have been strictly preserved. An automated verification suite (`scripts/verify_benchmark_integrity.py` and `tests/test_benchmark_integrity.py`) was introduced to recompute classification metrics directly from parquet score streams and binary ground-truth labels without relying on pre-rendered summary tables.

In addition, an industrial model bundle persistence architecture (`src/models/persistence.py`) was implemented and tested (`tests/test_model_persistence.py`), establishing full cold-restart equivalence while honoring strict feature schemas and avoiding unsafe deserialization.

---

## 2. Recomputed Benchmark Metrics vs Authoritative Artifacts

All model metrics were verified by executing:
```powershell
python scripts/verify_benchmark_integrity.py
```
This recomputes every confusion matrix entry (TP, FP, TN, FN), Precision, Recall, F1-score, ROC-AUC, PR-AUC, and empirical test-set False Positive Rate (FPR) across 449,919 test rows for SWaT and 172,801 test rows for WaDi.

### 2.1 SWaT Verification Summary (449,919 Test Observations)

| Model | Status | Recomputed F1 | Reported F1 | Recomputed ROC-AUC | Reported ROC-AUC | Held-Out FPR |
|---|---|---|---|---|---|---|
| **Isolation Forest** | MATCH (100.0%) | 0.6577 | 0.6577 | 0.8123 | 0.8123 | 5.61% |
| **DBSCAN** | MATCH (100.0%) | 0.2241 | 0.2241 | 0.5630 | 0.5630 | 0.00% |
| **Autoencoder** | MATCH (100.0%) | 0.3853 | 0.3853 | 0.7719 | 0.7719 | 30.08% |
| **GMM** | MATCH (100.0%) | 0.4074 | 0.4074 | 0.7583 | 0.7583 | 25.13% |
| **Equal-Weight Ensemble** | MATCH (100.0%) | 0.4406 | 0.4406 | 0.7937 | 0.7937 | 23.40% |

### 2.2 WaDi.A2 Verification Summary (172,801 Test Observations)

| Model | Status | Recomputed F1 | Reported F1 | Recomputed ROC-AUC | Reported ROC-AUC | Held-Out FPR |
|---|---|---|---|---|---|---|
| **Isolation Forest** | MATCH (100.0%) | 0.3540 | 0.3540 | 0.6865 | 0.6865 | 5.48% |
| **DBSCAN** | MATCH (100.0%) | 0.1706 | 0.1706 | 0.5471 | 0.5471 | 0.00% |
| **Autoencoder** | MATCH (100.0%) | 0.2789 | 0.2789 | 0.6128 | 0.6128 | 6.77% |
| **GMM** | MATCH (100.0%) | 0.2788 | 0.2788 | 0.6173 | 0.6173 | 6.79% |
| **Equal-Weight Ensemble** | MATCH (100.0%) | 0.2680 | 0.2680 | 0.6186 | 0.6186 | 6.84% |

**Verification Result**: 10/10 models achieve an exact mathematical match across all 8 reported decimal places with zero discrepancies in point-level predictions or ROC curves.

---

## 3. Discrepancy Audits and Resolutions

### 3.1 Event Block Counts vs Cataloged Physical Scenarios
An audit of attack event numbers revealed two distinct ways attack counts are referenced in the literature and repository:
1. **Contiguous Binary Label Blocks**: In the raw test parquet files, whenever `is_anomaly == 1` continuously, it forms a contiguous segment.
   - SWaT has **35 contiguous label blocks** (The baseline equal-weight ensemble detects 24/35 = 68.6%).
   - WaDi has **14 contiguous label blocks** (The baseline equal-weight ensemble detects 9/14 = 64.3%).
2. **Cataloged Physical Scenarios**: In `scenario_eval.csv`, attack periods that occurred within the same physical stage or testbed run are cataloged as discrete attack scenarios:
   - SWaT has **31 cataloged physical attack scenarios** (Ensemble detects 21/31 = 67.7%).
   - WaDi has **14 cataloged physical scenarios** (Ensemble detects 10/14 = 71.4%).

Both representations are mathematically valid and verified. `reproducibility_manifest.json` now records both numbers explicitly to eliminate confusion during academic defense.

### 3.2 Validation-FPR Calibration vs Held-Out Test FPR
The calibration methodology sets the anomaly decision threshold on the **unlabeled normal validation set** such that $\text{FPR}_{\text{val}} \le 1.0\%$ (99th percentile of normal scores).
However, when evaluated against the held-out test set containing attacks and unseen normal variations:
- SWaT Isolation Forest test FPR rose to **5.61%**.
- SWaT Ensemble test FPR rose to **23.40%** (due to Autoencoder/GMM overreacting).
- WaDi Isolation Forest test FPR rose to **5.48%**.
- WaDi Ensemble test FPR rose to **6.84%**.

This documents a critical lesson in industrial ML: calibration on normal validation data does not guarantee bounded false alarms under non-stationary process drift without temporal persistence filtering.

### 3.3 Latency Measurement Methodology
- Latency metrics reported in `metrics.json` (SWaT: 0.088 ms mean / 0.165 ms p99; WaDi: 0.091 ms mean / 0.174 ms p99) represent single-step CPU vector inference time for tabular feature evaluation.
- They do **not** include network round-trips or stream buffering.

---

## 4. Real-Testbed Model Artifact Persistence (Phase 5B)

### 4.1 Industrial Model Bundle Design
The `IndustrialModelBundle` class (`src/models/persistence.py`) encapsulates all state required for cold-start production inference:
1. **Fitted Detector Instance**: Serialized scikit-learn or PyTorch state dict.
2. **Preprocessing State**: Pre-fitted `RobustScaler` / `StandardScaler`.
3. **Strict Feature Schema**: Ordered list of input sensor/actuator names (`feature_names`).
4. **Score Normalizer**: Fitted min/max or quantile normalizer.
5. **Operating Threshold**: Exact calibrated float value.
6. **Provenance Manifest**: Architecture type, framework versions, training timestamp, and source dataset identity.

### 4.2 Cold-Start Verification Test
Implemented in `tests/test_model_persistence.py::test_bundle_save_and_cold_start`:
1. Bundle is saved to a versioned directory (`models/swat/v1.0.0/` or temporary sandbox).
2. The active Python process model instance is deleted (`del bundle`).
3. A freshly initialized bundle is loaded from disk.
4. An identical validation sample of 100 rows is scored.
5. Absolute difference between pre-save and post-reload scores is verified to be $< 10^{-12}$ (machine precision equality).

### 4.3 Production Honesty Notice
The Streamlit dashboard modes (`SWaT Analysis` and `WaDi Analysis`) load precomputed score streams from parquet tables for interactive historical exploration. The dashboard is a forensic replay and decision-support tool, not an in-line real-time SCADA controller.
