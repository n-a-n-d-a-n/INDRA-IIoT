# Comprehensive Experiment Results: Baseline vs. End-Semester Innovations

## 1. Overview of Experimental Artifacts

All experimental outputs from Phase 5 and Phase 6 are archived in versioned, isolated directories. None of the original benchmark artifacts in `results/swat/`, `results/wadi/`, or `models/synthetic/` were modified.

| Experiment ID | Directory / File | Description |
|---|---|---|
| **Phase 5A** | `results/reproducibility_manifest.json` | Recomputed baseline metrics, thresholds, manifests, and latency |
| **Phase 6A** | `results/experiments/diagnosis_phase6a/diagnosis_report.json` | Anomaly score variance, normal calibration, and failure analysis |
| **Phase 6B** | `results/experiments/ensemble_weighted_v1/ensemble_experiment_results.json` | Validation-calibrated stability-weighted ensemble evaluation |
| **Phase 6C** | `results/experiments/temporal_filter_v1/temporal_filter_results.json` | Temporal persistence filter ablation across $k \in \{1, 3, 5, 10\}$ |
| **Phase 6D** | `src/features/process_monitor.py` | Sensor-actuator relationship monitor for WaDi flow spoofing |
| **Phase 6E** | `src/drift/adaptation.py` | Controlled shadow adaptation manager with anomaly shielding & gate |

---

## 2. Baseline vs. Experimental Metric Comparison Tables

> **Source-of-Truth Note:** Earlier draft summaries contained preliminary estimates (`67,552` FP, `18.42%` FPR, `76.2%` reduction). All figures below reflect the **actual verified JSON artifacts** in `results/reproducibility_manifest.json`, `results/experiments/ensemble_weighted_v1/ensemble_experiment_results.json`, and `results/experiments/temporal_filter_v1/temporal_filter_results.json`.

### 2.1 SWaT Testbed (449,919 Test Observations, 54,584 True Attack Timestamps)

| Configuration | Precision | Recall | F1-Score | ROC-AUC | Test FPR | FP Count | Event Coverage (35 Blocks) | Median Delay |
|---|---|---|---|---|---|---|---|---|
| **Original Equal-Weight Ensemble ($\tau=0.4533$)** | 0.3100 | 0.7615 | 0.4406 | 0.8332 | 23.40% | 92,512 | 24 / 35 (68.6%) | 4.0s |
| **Original Isolation Forest** | **0.6490** | 0.6666 | **0.6577** | 0.8298 | **4.98%** | **19,677** | 18 / 35 (51.4%) | 57.5s |
| **Stability-Weighted Ensemble (Exp. v1, $\tau=0.55$)** | 0.1699 | **0.9031** | 0.2860 | **0.8346** | 60.91% | 240,793 | **32 / 35 (91.4%)** | **0.0s** |
| **Ensemble + Persistence ($w=3, k=3$)** | 0.3174 | 0.7578 | 0.4474 | — | 22.50% | 88,945 | 24 / 35 (68.6%) | 9.5s |
| **Ensemble + Persistence ($w=5, k=4$)** | 0.3162 | 0.7581 | 0.4462 | — | 22.64% | 89,493 | 24 / 35 (68.6%) | 11.5s |
| **Ensemble + Persistence ($w=10, k=7$)** | 0.3165 | 0.7580 | 0.4466 | — | 22.60% | 89,338 | 22 / 35 (62.9%) | 10.5s |
| **Ensemble + Persistence ($w=15, k=10$)** | 0.3174 | 0.7575 | 0.4473 | — | 22.50% | 88,939 | 22 / 35 (62.9%) | 9.5s |

### 2.2 WaDi.A2 Testbed (172,801 Test Observations, 9,977 True Attack Timestamps)

| Configuration | Precision | Recall | F1-Score | ROC-AUC | Test FPR | FP Count | Event Coverage (14 Blocks) | Median Delay |
|---|---|---|---|---|---|---|---|---|
| **Original Equal-Weight Ensemble ($\tau=0.9429$)** | 0.2269 | 0.3275 | 0.2680 | 0.6358 | 6.84% | 11,133 | 9 / 14 (64.3%) | 22.0s |
| **Original Isolation Forest** | **0.2407** | 0.1264 | 0.1658 | **0.7551** | **2.44%** | **3,977** | 6 / 14 (42.9%) | 244.5s |
| **Stability-Weighted Ensemble (Exp. v1, $\tau=0.55$)** | 0.0663 | **0.7256** | 0.1215 | 0.6765 | 62.62% | 101,957 | **14 / 14 (100.0%)** | **0.0s** |
| **Ensemble + Persistence ($w=3, k=3$)** | 0.2276 | 0.3177 | 0.2652 | — | 6.61% | 10,761 | 9 / 14 (64.3%) | 24.0s |
| **Ensemble + Persistence ($w=5, k=4$)** | 0.2274 | 0.3175 | 0.2650 | — | 6.61% | 10,761 | 9 / 14 (64.3%) | 25.0s |
| **Ensemble + Persistence ($w=10, k=7$)** | 0.2299 | 0.3108 | 0.2643 | — | 6.38% | 10,389 | 8 / 14 (57.1%) | 18.5s |
| **Ensemble + Persistence ($w=15, k=10$)** | 0.2336 | 0.3181 | **0.2694** | — | 6.39% | 10,412 | 8 / 14 (57.1%) | 22.5s |

---

## 3. Analysis of Critical Engineering Trade-Offs

### 3.1 Verified False Alarm Impact
- On **SWaT**, the baseline equal-weight ensemble produced **92,512 false positive timestamps** (23.40% test FPR); persistence filtering ($w=15, k=10$) reduced false positives to **88,939** (**-3.86%**).
- On **WaDi.A2**, persistence filtering ($w=10, k=7$) reduced equal-ensemble false positives from **11,133** (6.84% FPR) to **10,389** (**-6.68%**).
- Meanwhile, **Isolation Forest alone** remains the strongest low-FPR single detector on both benchmarks (SWaT FPR = **4.98%**, WaDi FPR = **2.44%**).
- In **Stability-Weighted Ensemble (Exp. v1)** evaluated at $\tau=0.55$, event coverage increased substantially (**32/35 = 91.4%** on SWaT; **14/14 = 100.0%** on WaDi), at the expense of substantially higher point-wise FPR (**60.91%** on SWaT; **62.62%** on WaDi) because $\tau=0.55$ is much looser than the 99th-percentile validation threshold calibrated for that score distribution.

### 3.2 Recall, Event Coverage, and Latency Trade-Offs
1. **Persistence Window Trade-off:** Sliding-window persistence ($w=10, w=15$) traded **2 of 35** SWaT events ($24 \to 22$) and **1 of 14** WaDi events ($9 \to 8$) while filtering brief single-sample spikes.
2. **Threshold vs. Recall Trade-off:** Experiment v1 demonstrates the direct trade-off between maximizing attack-event recall (up to 100% on WaDi) and bounding operational alarm fatigue.

### 3.3 Physical Consistency Monitoring (`ProcessConsistencyMonitor`)
- In synthetic and unit verification (`tests/test_process_monitor.py`), `ProcessConsistencyMonitor` detects pump-flow contradictions (e.g., pump `STATUS=2` while flow remains near zero) when statistical marginal distributions appear normal.

---

## 4. Verification and Reproduction Instructions

All results can be reproduced directly on the command line:

```powershell
# 1. Run the complete automated test suite
python -m pytest tests/ -v

# 2. Verify baseline benchmark integrity and generate reproducibility manifest (requires local datasets/scores)
python scripts/verify_benchmark_integrity.py

# 3. Execute Phase 6 diagnostic, weighted ensemble, and temporal filtering experiments
python scripts/experiment_phase6.py

# 4. Run dataset-independent unit tests
python -m pytest -m unit -v

# 5. Launch the Streamlit dashboard
python -m streamlit run dashboard/app.py
```
