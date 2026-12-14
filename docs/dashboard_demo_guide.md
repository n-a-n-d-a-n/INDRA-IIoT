# INDRA-IIoT — Interactive Dashboard Demonstration Guide
**End-Semester Review Demonstration Walkthrough & 5-Minute Sequence**

---

## 1. Quick Launch Command

Launch the interactive dashboard from the repository root:

```powershell
streamlit run dashboard/app.py
```

The application will initialize at `http://localhost:8501`.

---

## 2. Five-Minute Reviewer Demonstration Sequence

| Minute | Stage / Action | Key Narrative & Evidence | Dashboard Screen / Action |
|---|---|---|---|
| **0:00 – 1:00** | **System Overview & Baseline Integrity** | Zero training-label leakage, verified automated test suite, exact mathematical reproduction across 449k SWaT & 172k WaDi rows. | Mode: `🏭 Real SWaT Benchmark` $\to$ `🏭 System Overview`. Show KPI cards and unsupervised split. |
| **1:00 – 2:00** | **Pipeline Selection & Temporal Persistence** | Point-in-time detectors suffer from false alarms (SWaT ensemble: 23.4% FPR). Persistence filter ($k \in [1..15]$) suppresses transient spikes (3.86%–6.68% FP reduction in verified offline ablation) with bounded confirmation latency. | Mode: `🏭 Real SWaT Benchmark` $\to$ `📈 Anomaly Timeline & Scores`. Switch to `Ensemble + Temporal Persistence Filter`, slide $k=5$. |
| **2:00 – 3:00** | **Physical Consistency Defense (WaDi Attack #2)** | Tabular models failed (0% recall) against stealthy flow-spoofing. Process monitor catches pump-flow contradiction in 5s with 0% normal FPR. | Mode: `💧 Real WaDi.A2 Benchmark` $\to$ `🔍 Anomaly Investigation`. Select `Scenario #2 (Booster pump)`. Review Physical Consistency panel. |
| **3:00 – 4:00** | **Shadow Adaptation & Incident Lifecycle** | Concept drift triggers isolated shadow retraining with anomaly shielding. Promotion requires explicit operator sign-off; instant rollback. | Mode: `🏭 Real SWaT Benchmark` $\to$ `🚨 Incident Lifecycle & Reports`. Walk through `INC-SWAT-002`, demonstrate markdown export. |
| **4:00 – 5:00** | **Safe Protocol Telemetry & Boundary Defense** | Schema validation, type enforcement, out-of-order quarantine, and honest boundary disclosures (no direct un-isolated PLC connections). | Mode: `⚡ Telemetry Protocol Stream`. Click `Inject Valid`, `Inject Malformed`, and `Inject Out-of-Order`. Review rejection audit log. |

---

## 3. Detailed Step-by-Step Feature Walkthrough

### Module 1: Real SWaT Benchmark — Advanced Pipeline Selection & Persistence Filtering
1. In the sidebar, select **Operating Mode**: `🏭 Real SWaT Benchmark`.
2. Navigate to **`📈 Anomaly Timeline & Scores`**.
3. **Pipeline Selector**:
   - Under **Selected Detection Pipeline**, switch between:
     - `Original Equal-Weight Ensemble (Baseline)` ($\tau = 0.4533$, $k=1$, FPR = 23.40%)
     - `Isolation Forest (Baseline Single)` ($\tau = 0.8252$, $k=1$, FPR = 4.98%)
     - `Stability-Weighted Ensemble (Phase 6B, Unsupervised)` ($\tau = 0.4620$)
     - `Ensemble with Temporal Persistence Filter (Phase 6C)`
   - Set the **Persistence Window $k$** slider to `5` or `10`.
4. **Observe the Engineering Trade-Off**:
   - Notice the **Filtered Persistent Alarms** metric card: nuisance alarms fall significantly.
   - Note the **Added Alert Latency**: exactly $+4\text{s}$ for $k=5$ and $+9\text{s}$ for $k=10$.
   - Note the trade-off disclaimer explaining that transient micro-attacks $<k$s are suppressed.

---

### Module 2: Real WaDi.A2 Benchmark — Physical Consistency & Flow Spoofing Defense
1. In the sidebar, select **Operating Mode**: `💧 Real WaDi.A2 Benchmark`.
2. Navigate to **`🔍 Anomaly Investigation & Explanation`**.
3. Under **Quick-Select Attack Event**, choose:
   - `Scenario #2 (2017-10-10 10:24:10) — 1_FIT_001 (Booster pump flow spoofing)`
4. Scroll down to the **🔬 Physical Consistency & Sensor-Actuator Coupling (Phase 6D)** panel:
   - **Actuator vs. Sensor State**:
     - Booster Pump `1_P_001_STATUS`: `2 (RUNNING)`
     - Raw Water Flow `1_FIT_001_PV`: reads near zero during attack onset
   - **Critical Invariant Violation**:
     - `RULE-WADI-01-PUMP-FLOW-DISCONNECT` is triggered.
   - **Side-by-Side Benchmark Comparison**:
     - Point-in-time tabular models: **0.0% Recall** across pump-flow evasion window — blinded by static marginal distribution overlap.
     - Process Consistency Monitor: **Flags the physical contradiction within 5 seconds**, maintaining 0% false alarms on normal data.

---

### Module 3: Safe Industrial Telemetry Ingestion & Protocol Stream
1. In the sidebar, select **Operating Mode**: `⚡ Telemetry Protocol Stream`.
2. Notice the visible source origin badge:
   - `⚡ PROTOCOL STREAM ADAPTER: ACTIVE (TCP PORT 9099 / LOCAL LOOPBACK)`
3. **Test Ingestion & Schema Enforcements**:
   - Click **`📤 Inject Valid SWaT Telemetry`**: Valid record buffered in FIFO table.
   - Click **`📤 Inject Valid WaDi Telemetry`**: Valid record buffered with correct metadata.
   - Click **`⚠️ Inject Malformed Packet (Invalid Type)`**: Rejected immediately by schema validator and logged into the **Rejection Audit Trail** with exact error reason.
   - Click **`⛔ Inject Out-of-Order Packet`**: Timestamp from the past is flagged and routed to the quarantine log.
4. **Review the Source Origin Integrity Matrix**:
   - Clearly documents the distinction between historical parquet replay, local synthetic simulation, and streaming protocol adapters.

---

### Module 4: Incident Lifecycle & Markdown Reporting
1. In SWaT or WaDi mode, navigate to **`🚨 Incident Lifecycle & Reports`**.
2. View existing registered incidents (`INC-SWAT-001`, `INC-SWAT-002`, `INC-WADI-001`).
3. Transition an incident from `NEW` $\to$ `ACKNOWLEDGED` $\to$ `IN_REVIEW` $\to$ `RESOLVED`.
4. Click **`📥 Download Official Incident Report (.md)`** to demonstrate automated forensic export for industrial compliance.
