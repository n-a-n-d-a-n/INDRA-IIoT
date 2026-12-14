# INDRA-IIoT — Known Limitations & Honest Technical Disclosures
**End-Semester Review Technical Integrity Assessment**

---

## 1. Purpose of this Document

In compliance with academic integrity and the non-negotiable protection rules of the INDRA-IIoT project, this document provides an explicit, unvarnished accounting of known limitations, architectural trade-offs, and remaining scope boundaries.

---

## 2. Telemetry, Hardware & Industrial Connectivity Limitations

### 2.1 Absence of Live Physical PLC Integration
- **Status**: Telemetry streams are derived from authenticated historical benchmark datasets (iTrust SWaT 2015 and WaDi.A2 2017) and local procedural simulations.
- **Reality**: There is no live physical RS-485, Modbus TCP, EtherNet/IP, PROFINET, or OPC UA connection to active factory hardware in this environment.
- **Why**: Connecting experimental ML software directly to active physical PLCs without hardware data diodes or certified safety PLC interlocks introduces unacceptable industrial hazards.

### 2.2 Dashboard Operational Model
- **Status**: The Streamlit dashboard is an interactive **forensic investigation, incident lifecycle, and historical replay platform**.
- **Reality**: The dashboard loads precomputed score streams from Snappy-compressed Parquet files for microsecond-level query performance. It is a decision-support and forensic audit tool, not an in-line SCADA controller.

---

## 3. Algorithmic & Modeling Limitations

### 3.1 Point-in-Time Neural Reconstruction Instability
- **Status**: On high-dimensional raw SWaT telemetry (40 active channels), the PyTorch Autoencoder exhibits high reconstruction error variance on normal hydraulic transients.
- **Consequence**: Raw point-in-time Autoencoder predictions yield high false-positive rates on held-out test data (**76.00%** on SWaT, `results/swat/model_metrics.json`). While stability weighting and temporal persistence filters alter the recall/precision trade-off, Isolation Forest remains the lowest-FPR individual tabular detector (**4.98%** on SWaT, **2.44%** on WaDi).

### 3.2 Detection Delay vs. Nuisance Alarm Trade-Off
- **Status**: Temporal persistence filtering ($k \in [3..15]$) suppresses single-sample false spikes (reducing FP counts by 3.86% on SWaT and up to 6.68% on WaDi in `results/experiments/temporal_filter_v1/temporal_filter_results.json`, and downsampling-dependent reductions in interactive replay).
- **Consequence**:
  1. Introduces a deterministic confirmation latency of $(k-1)$ seconds (+4s for $k=5$, +9s for $k=10$) in consecutive run-length mode.
  2. Suppresses transient single-pulse micro-attacks whose duration is strictly less than $k$ seconds.

### 3.3 Physical Consistency Rule Scope
- **Status**: The `ProcessConsistencyMonitor` completely resolves WaDi Attack #2 (flow-spoofing evasion).
- **Limitation**: The monitor currently models primary actuator-sensor coupling invariants (pumps to flowmeters, valves to flow/pressure). It does not model full 3D computational fluid dynamics or complex chemical reaction stoichiometry.
- **Causality Notice**: All monitor outputs are explicitly labeled as **statistical and physical invariant consistency evidence**, never unproven causal attribution.

---

## 4. Operational & Drift Adaptation Boundaries

### 4.1 Shadow Container Isolation (No Automatic Retraining)
- **Status**: Concept drift adaptation (`ShadowAdaptationManager`) operates strictly in an isolated shadow container.
- **Limitation**: Production models never retrain automatically on unverified streaming data. Promotion to active status requires manual operator review with technical justification and authorization credentials.

### 4.2 Standards & Certification Status
- **Status**: System architecture incorporates security and logging patterns inspired by **NIST SP 800-82 Rev. 2** and **ISA/IEC 62443**.
- **Reality**: INDRA-IIoT has **not** undergone formal accredited third-party certification. Any claims of production readiness refer to algorithmic rigor and architectural design, not certified industrial safety integrity levels (SIL).
