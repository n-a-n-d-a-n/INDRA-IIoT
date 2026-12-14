# INDRA-IIoT: Machine Learning Technical Report
## Mathematical Formulations, Preprocessing Pipelines, Algorithm Architectures, and Empirical Benchmark Evaluations

---

### Executive Summary
This document provides an exhaustive, mathematically rigorous technical specification of the Machine Learning (ML) and Deep Learning (DL) subsystems within INDRA-IIoT. Evaluated across **449,919 continuous SWaT SCADA samples** and **172,801 WaDi.A2 distribution network samples**, INDRA-IIoT operates under strict unsupervised industrial discipline: all models, scalers, and score normalizers are derived exclusively from attack-free normal telemetry with zero label leakage.

---

## 1. DATASETS AND DATA ENGINEERING DISCIPLINE

Industrial cyber-physical anomaly detection operates under severe operational constraints. True cyber-attacks are vanishingly rare in production and impossible to exhaustively catalog in advance. Therefore, supervised classification on attack labels is strictly rejected in favor of unsupervised normal modeling.

### 1.1 Secure Water Treatment (SWaT) Benchmark
- **Testbed Description:** Physical testbed developed by iTrust at Singapore University of Technology and Design (SUTD). Replicates a 6-stage continuous municipal water treatment plant producing 5 gallons/minute.
- **Physical Stages:**
  - Stage 1 ($P1$): Raw water intake, storage, and motorized valve $MV101$.
  - Stage 2 ($P2$): Chemical dosing (coagulant, sodium hypochlorite).
  - Stage 3 ($P3$): Ultrafiltration (UF) feed and membrane backwashing.
  - Stage 4 ($P4$): Dechlorination (sodium bisulfite) and RO feed.
  - Stage 5 ($P5$): Reverse Osmosis (RO) high-pressure desalinization.
  - Stage 6 ($P6$): Disinfection and clean water distribution.
- **Data Partitioning & Ingestion:**
  - Total Raw Features: 51 physical instrument tags (analog transmitters and digital actuators).
  - Actuator Variance Audit: 11 digital actuator channels exhibit zero variance across normal operations (channels held constant during baseline production). To prevent singular covariance matrices and degenerate tree splits, these 11 channels are dropped derived strictly from Train Normal:
    $$\text{Dropped Channels} = \{P102, P201, P202, P204, P206, P301, P401, P403, P404, P502, P601\}$$
  - Active Monitored Channels: **40 continuous channels**.
  - Normal Telemetry Set: 495,000 continuous rows recorded at 1Hz (~5.7 days of operation). 100% attack-free.
  - Evaluation Attack Set: 449,919 continuous rows recorded at 1Hz (~5.2 days) containing 54,584 anomalous points (12.13% anomaly prevalence) spanning 35 contiguous attack episodes cataloged across 41 documented scenarios.
- **Data Split Strategy:**
  - **Train Normal (70%):** First 346,500 samples (Dec 22 16:30 – Dec 26 16:44). Used exclusively to fit unsupervised model parameters.
  - **Validation Normal (30%):** Next 148,500 samples (Dec 26 16:45 – Dec 28 09:59). Used exclusively for percentile score normalization and threshold calibration (target $\text{FPR} = 1.0\%$).
  - **Evaluation Test Set:** 449,919 samples (Dec 28 10:00 – Jan 02 15:00). Contains ground truth attack labels used solely for final post-hoc metric scoring.

### 1.2 Water Distribution (WaDi.A2) Benchmark
- **Testbed Description:** Physical municipal water distribution grid testbed developed by iTrust, comprising raw water extraction, elevated storage reservoirs, 6 consumer supply loops, and return drains.
- **Data Partitioning & Ingestion:**
  - Total Raw Features: 127 sensor and actuator columns.
  - Missing Value & Variance Audit:
    - 4 empty/uninstrumented columns dropped (`2_LS_001_AL`, `2_LS_002_AL`, `2_P_003_SPEED`, `2_P_004_SPEED`).
    - 30 constant zero-variance actuator channels dropped.
  - Active Monitored Channels: **93 continuous channels**.
  - Normal Telemetry Set: 784,571 continuous 1Hz samples (~9 days). 100% attack-free.
  - Evaluation Attack Set: 172,801 continuous 1Hz samples (~2 days) containing 9,977 anomalous points (5.77% anomaly prevalence) across 14 documented cyber-physical attack scenarios.

### 1.3 Preprocessing Pipeline (`src/preprocessing/pipeline.py`)
1. **Missing Value Imputation:** Forward fill (`ffill`) followed by backward fill (`bfill`) for transient sensor transmission drops. Any remaining unparseable tokens are imputed with the median of the normal training partition.
2. **Robust Feature Scaling:** Standard min-max normalization is vulnerable to extreme sensor outliers during attacks. INDRA-IIoT utilizes `RobustScaler`, centering features around the median and scaling by the Interquartile Range (IQR):
   $$x_{i, j}^{\text{scaled}} = \frac{x_{i, j} - \text{Median}(X_j^{\text{train}})}{\text{IQR}(X_j^{\text{train}})} = \frac{x_{i, j} - Q_2(X_j^{\text{train}})}{Q_3(X_j^{\text{train}}) - Q_1(X_j^{\text{train}})}$$
   The median and IQR vectors are computed strictly on the normal training set and frozen.

---

## 2. MACHINE LEARNING ALGORITHM SPECIFICATIONS

INDRA-IIoT implements four foundational unsupervised model classes, each targeting a distinct mathematical aspect of anomalous data geometry.

```
                         ┌────────────────────────────────────────────────────────┐
                         │              Input Telemetry Vector x ∈ R^d            │
                         └──────────────────────────┬─────────────────────────────┘
                                                    │
                 ┌──────────────────┬───────────────┴───────────────┬──────────────────┐
                 │                  │                               │                  │
                 ▼                  ▼                               ▼                  ▼
        ┌─────────────────┐ ┌───────────────┐              ┌─────────────────┐ ┌───────────────┐
        │Isolation Forest │ │  Autoencoder  │              │ Gaussian Mixture│ │     DBSCAN    │
        │ Tree Isolation  │ │Reconstruction │              │  Log-Likelihood │ │Density Cluster│
        └────────┬────────┘ └───────┬───────┘              └────────┬────────┘ └───────┬───────┘
                 │ s_IF             │ s_AE                          │ s_GMM            │ s_DBSCAN
                 ▼                  ▼                               ▼                  ▼
        ┌──────────────────────────────────────────────────────────────────────────────────────┐
        │             Empirical Percentile Score Normalizer [P_1(val), P_99(val)]              │
        └──────────────────────────────────────────┬───────────────────────────────────────────┘
                                                   │
                                                   ▼
        ┌──────────────────────────────────────────────────────────────────────────────────────┐
        │                 Multi-Model Ensemble Fusion (Equal or Stability-Weighted)             │
        └──────────────────────────────────────────┬───────────────────────────────────────────┘
                                                   │
                                                   ▼
        ┌──────────────────────────────────────────────────────────────────────────────────────┐
        │               Temporal Persistence Filtering (k Consecutive Seconds)                 │
        └──────────────────────────────────────────┬───────────────────────────────────────────┘
                                                   │
                                                   ▼
        ┌──────────────────────────────────────────────────────────────────────────────────────┐
        │                     Binary Alarm Verdict & Explainability Attributions               │
        └──────────────────────────────────────────────────────────────────────────────────────┘
```

### 2.1 Isolation Forest (`src/models/isolation_forest.py`)
- **Inductive Bias:** Anomalous observations are structurally easier to isolate from normal data points through random recursive hyperplanes.
- **Tree Construction Algorithm:**
  1. Given training dataset $X \in \mathbb{R}^{n \times d}$, recursively construct an isolation tree $T$.
  2. At each node, select a feature dimension $j \in \{1, \dots, d\}$ uniformly at random.
  3. Select a split value $p$ uniformly at random between $[\min(X_j), \max(X_j)]$.
  4. Partition samples into left child $X_L = \{x \mid x_j < p\}$ and right child $X_R = \{x \mid x_j \ge p\}$.
  5. Recursion terminates when $|X| \le 1$, tree depth reaches the limit $h_{\max} = \lceil \log_2(n) \rceil$, or all features are identical.
- **Anomaly Score Formulation:**
  For an ensemble of $t$ trees, the average path length $\mathbb{E}(h(x))$ is normalized by the expected path length $c(n)$ of an unsuccessful search in a binary search tree:
  $$c(n) = 2 \left( \ln(n - 1) + \gamma \right) - \frac{2(n - 1)}{n}$$
  where $\gamma \approx 0.5772156649$ is Euler's constant.
  The continuous anomaly score is:
  $$s_{\text{IF}}(x) = 2^{-\frac{\mathbb{E}(h(x))}{c(n)}}$$
- **Hyperparameter Configuration:**
  - `n_estimators`: 100 trees
  - `max_samples`: $\min(256, n)$
  - `contamination`: 0.01 (calibrated to 1.0% expected tail)
  - `random_state`: 42

### 2.2 Deep PyTorch Autoencoder (`src/models/autoencoder.py`)
- **Inductive Bias:** Normal process operations occupy a low-dimensional non-linear manifold within $\mathbb{R}^d$. An encoder-decoder bottleneck network trained on normal states will accurately reconstruct normal points but incur high reconstruction error on anomalous states.
- **Network Architecture:**
  $$\text{Input: } x \in \mathbb{R}^d \quad (d=40 \text{ in SWaT, } d=93 \text{ in WaDi})$$
  $$\text{Encoder:} \quad h_1 = \text{ReLU}(W_1 x + b_1), \quad W_1 \in \mathbb{R}^{64 \times d}$$
  $$h_2 = \text{ReLU}(W_2 h_1 + b_2), \quad W_2 \in \mathbb{R}^{32 \times 64}$$
  $$\text{Bottleneck Latent Space:} \quad z = \text{ReLU}(W_3 h_2 + b_3), \quad W_3 \in \mathbb{R}^{16 \times 32}$$
  $$\text{Decoder:} \quad h_4 = \text{ReLU}(W_4 z + b_4), \quad W_4 \in \mathbb{R}^{32 \times 16}$$
  $$h_5 = \text{ReLU}(W_5 h_4 + b_5), \quad W_5 \in \mathbb{R}^{64 \times 32}$$
  $$\text{Reconstruction:} \quad \hat{x} = W_6 h_5 + b_6, \quad W_6 \in \mathbb{R}^{d \times 64}$$
- **Objective Function:** Mean Squared Error (MSE) with L2 weight regularization:
  $$\mathcal{L}(\theta) = \frac{1}{B} \sum_{i=1}^B \frac{1}{d} \sum_{j=1}^d (x_{i, j} - \hat{x}_{i, j})^2 + \lambda \|\theta\|_2^2$$
- **Inference Anomaly Score:**
  $$s_{\text{AE}}(x) = \|x - \hat{x}\|_2^2 = \sum_{j=1}^d (x_j - \hat{x}_j)^2$$
- **Optimization Parameters:**
  - Optimizer: Adam ($\beta_1 = 0.9, \beta_2 = 0.999$)
  - Learning Rate: $1 \times 10^{-3}$ with cosine annealing decay
  - Batch Size: 256
  - Max Epochs: 40 with early stopping patience of 5 epochs on validation loss.

### 2.3 Gaussian Mixture Model (`src/models/gmm.py`)
- **Inductive Bias:** Normal industrial operational regimes correspond to a superposition of $K$ distinct multi-dimensional Gaussian clusters.
- **Probabilistic Formulation:**
  The probability density function is:
  $$p(x \mid \Theta) = \sum_{k=1}^K \pi_k \mathcal{N}(x \mid \mu_k, \Sigma_k)$$
  where $\pi_k$ is the mixture component prior ($\sum_{k=1}^K \pi_k = 1$), $\mu_k \in \mathbb{R}^d$ is the mean, and $\Sigma_k \in \mathbb{R}^{d \times d}$ is the covariance matrix.
  To ensure numerical tractability across $d=93$ channels, a diagonal covariance matrix is employed:
  $$\Sigma_k = \text{diag}(\sigma_{k, 1}^2, \dots, \sigma_{k, d}^2)$$
  The anomaly score is the negative log-likelihood:
  $$s_{\text{GMM}}(x) = -\ln p(x \mid \Theta) = -\ln \left( \sum_{k=1}^K \pi_k \prod_{j=1}^d \frac{1}{\sqrt{2\pi \sigma_{k, j}^2}} \exp\left( -\frac{(x_j - \mu_{k, j})^2}{2\sigma_{k, j}^2} \right) \right)$$
- **Optimization:** Expectation-Maximization (EM) algorithm iterated to convergence ($\Delta \ln L < 10^{-3}$) or 100 iterations.

### 2.4 Density-Based Spatial Clustering (DBSCAN) (`src/models/dbscan.py`)
- **Inductive Bias:** Normal telemetry resides in high-density geometric neighborhoods. Anomalies reside in sparse regions separated from core clusters.
- **Core Parameters:**
  - $\varepsilon$: Radius of metric neighborhood ($\varepsilon = 0.5$ on RobustScaled space).
  - $\text{MinPts}$: Minimum sample density within $\varepsilon$-ball ($\text{MinPts} = 10$).
  - Distance Metric: Euclidean metric with BallTree indexing for fast neighborhood search.
- **Anomaly Score:**
  $$s_{\text{DBSCAN}}(x) = \begin{cases} 1.0 & \text{if } x \in \text{Noise (Cluster ID } = -1\text{)} \\ 0.0 & \text{if } x \text{ belongs to an identified normal cluster} \end{cases}$$

---

## 3. MULTI-MODEL ENSEMBLE AND FILTERING ENGINE

### 3.1 Empirical Percentile Score Normalizer (`src/ensemble/normalization.py`)
Because raw anomaly scores exhibit vastly divergent distributions ($s_{\text{IF}} \in [0.4, 0.8]$, $s_{\text{AE}} \in [0.01, 100.0]$, $s_{\text{GMM}} \in [10.0, 5000.0]$), raw scores cannot be directly averaged. INDRA-IIoT implements an empirical percentile normalizer calibrated on the validation normal partition:

$$\tilde{s}_m(x) = \text{clip}\left(\frac{s_m(x) - P_{1}(s_m^{\text{val}})}{P_{99}(s_m^{\text{val}}) - P_{1}(s_m^{\text{val}})}, 0.0, 1.0\right)$$

This scales normal validation scores smoothly between $0.0$ and $1.0$, pinning the 99th percentile of normal operations to $1.0$.

### 3.2 Ensemble Fusion Formulations
1. **Equal-Weight Baseline Ensemble:**
   $$S_{\text{Equal}}(x) = \frac{1}{M} \sum_{m=1}^M \tilde{s}_m(x)$$
   where $M = 4$ ($\text{IF}, \text{AE}, \text{GMM}, \text{DBSCAN}$).
   An alert fires when $S_{\text{Equal}}(x) \ge \tau_{\text{ensemble}}$. On SWaT, $\tau_{\text{ensemble}} = 0.4533$ (calibrated to $1.0\%$ FPR on Validation Normal).

2. **Unsupervised Stability-Weighted Ensemble (Phase 6B):**
   Weighting models by inverse score variance on validation normal telemetry penalizes noisy detectors:
   $$w_m = \frac{\frac{1}{\text{Var}(\tilde{s}_m^{\text{val}}) + \epsilon}}{\sum_{j=1}^M \frac{1}{\text{Var}(\tilde{s}_j^{\text{val}}) + \epsilon}}$$
   - **SWaT Derived Weights:** $w_{\text{IF}} = 0.65, w_{\text{AE}} = 0.20, w_{\text{DBSCAN}} = 0.10, w_{\text{GMM}} = 0.05$.
   - **WaDi Derived Weights:** $w_{\text{IF}} = 0.50, w_{\text{AE}} = 0.20, w_{\text{DBSCAN}} = 0.15, w_{\text{GMM}} = 0.15$.

3. **Temporal Persistence Filter (Phase 6C):**
   Raw point-in-time thresholding suffers from high false alarms due to transient electromagnetic noise or single-second actuator delays. The persistence filter enforces a sliding window condition:
   $$\text{Alarm}_k(t) = \begin{cases} 1 & \text{if } \sum_{i=0}^{k-1} \mathbb{I}(S(t - i) \ge \tau) \ge k_{\min} \\ 0 & \text{otherwise} \end{cases}$$
   For a strict filter ($k=3, k_{\min}=3$), an alarm is confirmed only when the anomaly score exceeds threshold for 3 consecutive seconds.

---

## 4. COMPREHENSIVE EXPERIMENTAL BENCHMARK RESULTS

All results are extracted directly from verified evaluation artifacts (`results/swat/model_metrics.json`, `results/wadi/model_metrics.json`, and `results/experiments/`).

### 4.1 SWaT Benchmark Comprehensive Results
- **Evaluation Telemetry:** 449,919 samples, 54,584 ground truth anomalies (12.13% anomaly rate).
- **Attack Structure:** 35 contiguous attack episodes cataloged across 41 documented scenarios.

| Model / Pipeline | ROC-AUC | PR-AUC | Precision | Recall | F1-Score | Accuracy | FPR | TP | FP | FN | Events Detected | Median Delay |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Isolation Forest** | 0.8298 | **0.5183** | **0.6490** | 0.6666 | **0.6577** | **0.9158** | **0.0498** | 36,385 | **19,677** | 18,199 | 18 / 35 (51.4%) | 57.5 s |
| **DBSCAN** | 0.4967 | 0.1210 | 0.0513 | 0.0042 | 0.0078 | 0.8697 | 0.0108 | 231 | 4,269 | 54,353 | 4 / 35 (11.4%) | 392.0 s |
| **Autoencoder** | 0.5948 | 0.1464 | 0.1471 | **0.9489** | 0.2546 | 0.3260 | 0.7600 | **51,797** | 300,436 | **2,787** | **32 / 35 (91.4%)** | **0.0 s** |
| **GMM** | 0.5000 | 0.1213 | 0.0000 | 0.0000 | 0.0000 | 0.8787 | **0.0000** | 0 | 0 | 54,584 | 0 / 35 (0.0%) | — |
| **Equal Ensemble** | **0.8332** | 0.5002 | 0.3100 | 0.7615 | 0.4406 | 0.7654 | 0.2340 | 41,566 | 92,512 | 13,018 | 24 / 35 (68.6%) | 4.0 s |
| **Stability Ensemble** | **0.8346** | **0.5233** | 0.1699 | 0.9031 | 0.2860 | 0.4530 | 0.6091 | 49,293 | 240,793 | 5,291 | **32 / 35 (91.4%)** | **0.0 s** |

#### SWaT Temporal Persistence Filter Impact (Equal Ensemble)
| Persistence Window ($k$) | False Positives | FP Reduction (%) | FPR | Precision | Recall | F1-Score | Events Detected | Median Delay |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw ($k=1$)** | 92,512 | 0.0% | 0.2340 | 0.3100 | 0.7615 | 0.4406 | 24 / 35 | 4.0 s |
| **$k=3$ (3s filter)** | **88,945** | **-3.86% (-3,567)** | **0.2250** | **0.3174** | 0.7578 | **0.4474** | **24 / 35** | 9.5 s |
| **$k=5$ (5s filter)** | 89,493 | -3.26% | 0.2264 | 0.3162 | 0.7581 | 0.4462 | 24 / 35 | 11.5 s |
| **$k=10$ (10s filter)** | 89,338 | -3.43% | 0.2260 | 0.3165 | 0.7580 | 0.4466 | 22 / 35 | 10.5 s |

---

### 4.2 WaDi.A2 Benchmark Comprehensive Results
- **Evaluation Telemetry:** 172,801 samples, 9,977 ground truth anomalies (5.77% anomaly rate).
- **Attack Structure:** 14 documented cyber-physical attack scenarios.

| Model / Pipeline | ROC-AUC | PR-AUC | Precision | Recall | F1-Score | Accuracy | FPR | TP | FP | FN | Events Detected | Median Delay |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Isolation Forest** | **0.7551** | **0.1703** | **0.2407** | 0.1264 | 0.1658 | **0.9265** | **0.0244** | 1,261 | **3,977** | 8,716 | 6 / 14 (42.9%) | 244.5 s |
| **DBSCAN** | 0.5238 | 0.0585 | 0.0540 | 0.5229 | 0.0978 | 0.4433 | 0.5616 | 5,217 | 91,442 | 4,760 | 12 / 14 (85.7%) | 0.0 s |
| **Autoencoder** | 0.5429 | 0.0616 | 0.0594 | 0.5792 | 0.1078 | 0.4464 | 0.5618 | 5,779 | 91,470 | 4,198 | 12 / 14 (85.7%) | 0.0 s |
| **GMM** | 0.5172 | 0.0594 | 0.0585 | 0.5703 | 0.1061 | 0.4454 | 0.5623 | 5,690 | 91,548 | 4,287 | 11 / 14 (78.6%) | 0.0 s |
| **Equal Ensemble** | 0.6358 | 0.1435 | 0.2269 | 0.3275 | **0.2680** | 0.8967 | 0.0684 | 3,267 | 11,133 | 6,710 | 9 / 14 (64.3%) | 22.0 s |
| **Stability Ensemble** | 0.6765 | 0.1619 | 0.0663 | **0.7256** | 0.1215 | 0.3941 | 0.6262 | **7,239** | 101,957 | **2,738** | **14 / 14 (100%)** | **0.0 s** |

#### WaDi Temporal Persistence Filter Impact (Equal Ensemble)
| Persistence Window ($k$) | False Positives | FP Reduction (%) | FPR | Precision | Recall | F1-Score | Events Detected | Median Delay |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw ($k=1$)** | 11,133 | 0.0% | 0.0684 | 0.2269 | 0.3275 | 0.2680 | 9 / 14 | 22.0 s |
| **$k=3$ (3s filter)** | **10,761** | **-3.34% (-372)** | **0.0661** | **0.2319** | 0.3255 | **0.2706** | **9 / 14** | 24.5 s |
| **$k=5$ (5s filter)** | 10,764 | -3.31% | 0.0661 | 0.2316 | 0.3248 | 0.2702 | 9 / 14 | 27.5 s |

---

## 5. HARDWARE EXECUTION PROFILING & INFERENCE LATENCY

Real-time SCADA deployment requires inference cycles well below the standard 1Hz (1000 ms) industrial polling rate. All models were benchmarked on standard x86-64 hardware:

| Model | Training Time (SWaT 346k rows) | Total Batch Test Time (449k rows) | Single-Sample Latency (Mean) | P95 Latency | P99 Latency | Real-Time Feasible ($\le 1000\,\text{ms}$)? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Isolation Forest** | 9.20 s | 6.71 s | 21.96 ms | 23.66 ms | 25.11 ms | **YES (45 Hz)** |
| **Autoencoder** | 277.12 s | 0.46 s | **2.16 ms** | **2.61 ms** | **2.74 ms** | **YES (460 Hz)** |
| **GMM** | 2.15 s | 0.51 s | **1.29 ms** | **2.40 ms** | **2.58 ms** | **YES (775 Hz)** |
| **DBSCAN** | 29.05 s | 30.36 s | 28.80 ms | 30.51 ms | 32.92 ms | **YES (34 Hz)** |
| **Complete Ensemble Pipeline** | 317.52 s | 38.04 s | **54.21 ms** | **59.18 ms** | **63.35 ms** | **YES (18 Hz)** |

---

## 6. IN-DEPTH ANALYSIS & LESSONS LEARNED

1. **The Inadequacy of Pure Accuracy:** On SWaT, an uninformed model that classifies every sample as normal achieves $87.87\%$ accuracy, while detecting zero attacks. Similarly, on WaDi, a static normal classifier achieves $94.23\%$ accuracy. Accuracy is meaningless under extreme class imbalance. Precision-Recall AUC (PR-AUC), F1-Score, and Event Detection Rate must serve as authoritative metrics.
2. **Complementary Strengths of Tree vs. Neural Architectures:**
   - **Isolation Forest** acts as the high-precision guardian ($64.9\%$ precision on SWaT, $4.98\%$ FPR). It suppresses noise and alerts on distinct structural outliers.
   - **Deep Autoencoders** act as early-warning tripwires ($94.89\%$ recall, $0.0\text{s}$ detection delay). While its higher false alarm rate makes single-model deployment problematic, its high sensitivity allows the ensemble to capture multi-sensor coordinated attacks instantly.
3. **The Power of Temporal Persistence:** Physical fluid and chemical processes possess high physical inertia. An industrial attack cannot cause physical damage in 1 second. Demanding $k=3$ consecutive anomalous seconds eliminates thousands of transient false alarms without missing a single physical attack episode.
4. **The Critical Role of Physical Process Invariants:** Machine learning models evaluate statistical distances in feature space. In stealthy attacks (e.g., WaDi Attack #2), readings remain inside normal statistical ranges. Coupling ML with physical invariant checks (`ProcessConsistencyMonitor`) provides the final line of defense against cyber-spoofing.

---
*Report verified against authoritative JSON/Parquet evaluation artifacts and reproducible script executions.*
