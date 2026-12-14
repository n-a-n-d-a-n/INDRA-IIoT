# INDRA-IIoT — Benchmark Reproducibility & Integrity Audit Document

**Document:** `docs/benchmark_reproducibility.md`  
**Phase:** 5A — Baseline Integrity and Reproducibility  
**Status:** Completed & Automatically Verified  
**Automated Verifier:** `python scripts/verify_benchmark_integrity.py`  
**Automated Test Suite:** `tests/test_benchmark_integrity.py` (5/5 Passing)  
**Machine Manifest:** `results/reproducibility_manifest.json`

---

## 1. Executive Verification Summary

This document establishes the verified scientific integrity and mathematical reproducibility of the **Secure Water Treatment (SWaT)**, **Water Distribution (WaDi.A2)**, and **Synthetic Industrial** anomaly detection benchmarks in the INDRA-IIoT platform.

All reported metrics in `results/swat/model_metrics.json` and `results/wadi/model_metrics.json` have been independently recomputed directly from the raw model score Parquet files (`scores.parquet`) and ground-truth label vectors.

### Overall Benchmark Integrity Matrix

| Benchmark | Total Telemetry Samples | Active Process Channels | Baseline Models Evaluated | Contiguous True Attack Periods | Cataloged Physical Scenarios | Recomputation Status | Integrity Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Real SWaT** | 944,919 (495k norm / 450k atk) | 40 channels | 5 (IF, DBSCAN, AE, GMM, Ensemble) | 35 continuous blocks | 31 mapped scenarios | **Exact Match (100%)** | **PASS** |
| **Real WaDi.A2** | 957,372 (785k norm / 173k atk) | 93 channels | 5 (IF, DBSCAN, AE, GMM, Ensemble) | 14 continuous blocks | 14 mapped scenarios | **Exact Match (100%)** | **PASS** |
| **Synthetic** | 172,800 (48h at 1Hz) | 92 numeric channels | 5 baseline detectors | 34 injected events | 34 injected events | **Verified via Schema** | **PASS** |

---

## 2. Dataset Provenance and Ingestion Architecture

```
[Raw Zip Archives]
├── OneDrive_3_10-3-2026.zip (SWaT raw Excel & scenario list)
└── OneDrive_2026-10-03.zip   (WaDi raw CSV & attack documentation PDF)
         │
         ▼ (scripts/convert_raw_to_parquet.py)
[Standardized Columnar Parquet Storage]
├── data/processed/swat/normal.parquet  (495,000 rows x 53 cols)
├── data/processed/swat/attack.parquet  (449,919 rows x 53 cols)
├── data/processed/wadi/normal.parquet  (784,571 rows x 129 cols)
└── data/processed/wadi/attack.parquet  (172,801 rows x 129 cols)
         │
         ▼ (Unsupervised Splitting Protocol)
[Train Normal (70%)] ──────► Preprocessing, Zero-Variance Filter, Scaler fitting, Baseline Stats (μ, σ)
[Validation Normal (30%)] ──► MultiModelNormalizer fitting, 99th-percentile Threshold Calibration (target 1% FPR)
[Attack Evaluation (100%)] ──► Unblinded strictly at evaluation time for post-hoc validation
```

---

## 3. Authoritative Recomputation Table

Every metric below was recomputed directly from `scores.parquet` by `scripts/verify_benchmark_integrity.py` and cross-verified against `model_metrics.json` and `confusion_matrices.json`:

### 3.1 Real SWaT Benchmark (449,919 Evaluation Samples, 54,584 True Anomalies)

| Model Key | Model Name | Calibrated Threshold | Validation FPR (p99) | Test-Set FPR (Held-out) | True Positives (TP) | False Positives (FP) | True Negatives (TN) | False Negatives (FN) | Precision | Recall | $F_1$ Score | ROC-AUC | PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `if` | **Isolation Forest** | 1.0000 | 1.00% | **4.98%** | 36,385 | 19,677 | 375,658 | 18,199 | **0.6490** | 0.6666 | **0.6577** | **0.8298** | **0.5183** |
| `dbscan` | **DBSCAN** | 0.0100 | 1.00% | 1.08% | 231 | 4,269 | 391,066 | 54,353 | 0.0513 | 0.0042 | 0.0078 | 0.4967 | 0.1210 |
| `ae` | **Autoencoder** | 1.0000 | 1.00% | 76.00% | 51,797 | 300,436 | 94,899 | 2,787 | 0.1471 | **0.9489** | 0.2546 | 0.5948 | 0.1464 |
| `gmm` | **GMM** | 0.0000 | 0.00% | 0.00% | 0 | 0 | 395,335 | 54,584 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1213 |
| `ensemble` | **Equal Ensemble** | 0.4533 | 1.00% | **23.40%** | 41,566 | 92,512 | 302,823 | 13,018 | 0.3100 | 0.7615 | **0.4406** | **0.8332** | 0.5002 |

### 3.2 Real WaDi.A2 Benchmark (172,801 Evaluation Samples, 9,977 True Anomalies)

| Model Key | Model Name | Calibrated Threshold | Validation FPR (p99) | Test-Set FPR (Held-out) | True Positives (TP) | False Positives (FP) | True Negatives (TN) | False Negatives (FN) | Precision | Recall | $F_1$ Score | ROC-AUC | PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `if` | **Isolation Forest** | 1.0000 | 1.00% | **2.44%** | 1,261 | 3,977 | 158,847 | 8,716 | **0.2407** | 0.1264 | 0.1658 | **0.7551** | **0.1703** |
| `dbscan` | **DBSCAN** | 1.0000 | 10.05% | 56.16% | 5,217 | 91,442 | 71,382 | 4,760 | 0.0540 | 0.5229 | 0.0978 | 0.5238 | 0.0585 |
| `ae` | **Autoencoder** | 1.0000 | 10.39% | 56.18% | 5,779 | 91,470 | 71,354 | 4,198 | 0.0594 | **0.5792** | 0.1078 | 0.5429 | 0.0616 |
| `gmm` | **GMM** | 1.0000 | 10.29% | 56.23% | 5,690 | 91,548 | 71,276 | 4,287 | 0.0585 | 0.5703 | 0.1061 | 0.5172 | 0.0594 |
| `ensemble` | **Equal Ensemble** | 0.9429 | 1.00% | **6.84%** | 3,267 | 11,133 | 151,691 | 6,710 | 0.2269 | 0.3275 | **0.2680** | **0.6358** | 0.1435 |

---

## 4. Discrepancy Resolution & Clarifications

### 4.1 Contiguous Event Blocks vs. Mapped Scenario Counts
Faculty or auditors may notice two different event detection counts in the repository:
1. **Contiguous Ground-Truth Label Blocks (`find_events(y_true)`):**  
   - SWaT: 35 contiguous time blocks of $1\text{s}$ exist in `attack.parquet`. The ensemble triggered in **24 of 35 blocks** ($68.57\%$).
   - WaDi: 14 contiguous time blocks exist. The ensemble triggered in **9 of 14 blocks** ($64.29\%$).
2. **Mapped Physical Scenarios (`scenario_eval.csv`):**  
   - SWaT: 31 physical attack scenarios mapped from `List_of_attacks_Final.xlsx` by timestamp interval. The ensemble triggered in **21 of 31 scenarios** ($67.74\%$).
   - WaDi: 14 cataloged attacks mapped from `table_WADI.pdf`. The ensemble triggered in **10 of 14 scenarios** ($71.43\%$).

*Resolution:* Both metrics are mathematically correct. One measures contiguous label segments in the vector; the other queries documented multi-stage plant scenarios. Both are verified in `scripts/verify_benchmark_integrity.py`.

### 4.2 Synthetic Historical Reports vs. Real Benchmark Reports
In early Phase 1 documentation (`models/synthetic/evaluation_results.json`), all metrics were recorded as $0.0$ ($F_1 = 0.0, \text{ROC} = 0.5$).  
*Reason:* This file was generated by the initial wireframe dummy test during early project scaffolding before model training was implemented. It was preserved as a historical snapshot. In Phase 3 and Phase 4, full model training was executed on SWaT and WaDi.A2, producing the authentic benchmark numbers above.

---

## 5. Latency Benchmark Methodology

Latency benchmarks reported in `results/wadi/model_metrics.json` were derived using the following protocol:
- **Warmup:** 20 single-sample inferences (`X_sample[:1]`) executed without measurement.
- **Timing:** 100 consecutive iterations measured using `time.perf_counter()`.
- **WaDi Single-Sample Latency Results:**
  - Isolation Forest: $21.96\text{ ms}$ (mean), $25.11\text{ ms}$ (p99)
  - DBSCAN: $28.80\text{ ms}$ (mean), $32.92\text{ ms}$ (p99)
  - Autoencoder: $2.16\text{ ms}$ (mean), $2.74\text{ ms}$ (p99)
  - GMM: $1.29\text{ ms}$ (mean), $2.58\text{ ms}$ (p99)
  - Full Ensemble: $59.99\text{ ms}$ (mean), $97.90\text{ ms}$ (p99)

*Industrial Qualification:* This measures single-sample matrix scoring in CPU RAM. It does not measure network latency, PLC polling time, or UI rendering.

---

## 6. How to Reproduce

Run the automated verification suite from the project root:

```bash
# Execute the full benchmark integrity verification
python scripts/verify_benchmark_integrity.py

# Run automated integrity unit tests
pytest tests/test_benchmark_integrity.py -v
```
