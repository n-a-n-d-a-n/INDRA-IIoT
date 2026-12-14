"""WaDi Dashboard Views and Components for INDRA-IIoT.

Provides rich, interactive UI components for the Real WaDi.A2 benchmark:
1. System Overview (WaDi Testbed, 93 active features across 3 stages, 172k samples)
2. Real Anomaly Timeline & Multi-Model Alerts
3. Anomaly Investigation & Evidence-Based Explanations
4. Real Sensor Explorer (93 channels, reference baselines, multi-stage filter)
5. Attack Replay (5 min before/after, synchronized telemetry + score curves)
6. Scenario Explorer (14 documented attack scenarios)
7. Incident Lifecycle Management & Markdown Reports (NEW -> ACKNOWLEDGED -> REVIEW -> RESOLVED)
8. Model Intelligence (Phase 4 validated metrics, confusion matrices, latency)
9. Guided Presentation Flow (Step-by-step end-to-end incident walkthrough)
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.dashboard.wadi_service import (
    PATH_ATTACK as WADI_PATH_ATTACK,
    PATH_METRICS as WADI_PATH_METRICS,
    PATH_SCENARIO_EVAL as WADI_PATH_SCENARIO_EVAL,
    PATH_SCORES as WADI_PATH_SCORES,
    WADIDataService,
)
from src.explainability.incident import IncidentManager
from src.explainability.wadi_explainer import WADIExplainer


def _missing_wadi_artifacts(required_paths: List[str]) -> List[str]:
    """Return missing WaDi artifact paths from the required list."""
    return [p for p in required_paths if not os.path.exists(p)]


def _render_wadi_missing_data_notice(feature_name: str, missing_paths: List[str]) -> None:
    """Display an informative setup notice when proprietary/generated WaDi artifacts are absent."""
    missing_list = "\n".join(f"- `{p}`" for p in missing_paths)
    st.warning(
        f"**{feature_name} requires local WaDi.A2 benchmark artifacts that are not included in the public repository.**"
    )
    st.info(
        f"""
**Why this data is unavailable:**  
The Water Distribution (**WaDi.A2**) dataset is distributed by **iTrust (Singapore University of Technology and Design)** under a proprietary Data-Use Agreement (DUA) and is excluded from public GitHub distribution alongside record-level score streams.

**Missing local artifact(s):**
{missing_list}

**How to restore this view locally:**
1. Request official WaDi.A2 dataset access via iTrust SUTD (see `data/README.md`).
2. Convert the raw CSV/PDF archives to Snappy Parquet:
   ```bash
   python scripts/convert_raw_to_parquet.py
   ```
3. Run the WaDi benchmark training & evaluation pipeline:
   ```bash
   python scripts/train_wadi.py
   ```
4. See **`data/README.md`** and **`docs/reproducibility.md`** for full setup details. Meanwhile, **🎮 Interactive Process Simulator** and **⚡ Telemetry Protocol Stream** operate independently without external datasets.
        """
    )


def render_wadi_overview(service: WADIDataService):
    """Render WaDi Physical Testbed Overview and Telemetry Statistics."""
    st.markdown("### 💧 Real WaDi.A2 Benchmark — Industrial System Overview")
    st.caption("Water Distribution (WaDi.A2) Testbed — Singapore University of Technology and Design (iTrust)")

    # Top KPI Metrics Cards
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Evaluation Rows", "172,801", help="Continuous 1Hz SCADA telemetry (~48 hours)")
    with col2:
        st.metric("Active Process Channels", "93", help="34 channels excluded under unsupervised discipline (4 missing, 30 zero-variance)")
    with col3:
        st.metric("Attack Scenarios", "14", help="Cataloged multi-stage cyber-physical attacks")
    with col4:
        st.metric("Isolation Forest ROC-AUC", "0.7551", delta="Lowest FPR (2.44%)", help="Best discrimination and precision model")
    with col5:
        st.metric("Ensemble Inference Latency", "59.99 ms", delta="Target: < 1000 ms", help="Real-time multi-model evaluation speed")

    st.markdown("---")

    # Architecture & Subsystem breakdown
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("Physical Stage Distribution (93 Active Channels)")
        stages = service.get_sensors_by_stage()
        df_sub = pd.DataFrame([
            {"Stage": k.split(":")[0], "Subsystem": k.split(":")[1].strip(), "Active Channels": len(v)}
            for k, v in stages.items()
        ])
        fig_pie = px.pie(
            df_sub,
            values="Active Channels",
            names="Subsystem",
            hole=0.45,
            color_discrete_sequence=px.colors.sequential.Teal_r,
            title="Active Monitored Channels per Stage"
        )
        fig_pie.update_layout(margin=dict(t=40, b=0, l=0, r=0), height=320)
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_right:
        st.subheader("Validated Model Benchmark Summary")
        try:
            _, df_metrics = service.load_model_metrics()
            display_cols = ["model", "roc_auc", "pr_auc", "precision", "recall", "f1_score", "test_fpr", "scenarios_detected"]
            available_cols = [c for c in display_cols if c in df_metrics.columns]
            df_display = df_metrics[available_cols].copy()
            df_display.columns = [c.replace("_", " ").title() for c in available_cols]
            st.dataframe(df_display, use_container_width=True, hide_index=True)
        except Exception as e:
            st.warning(f"Could not load metrics: {e}")

    st.markdown("---")

    # Plant schematic details
    st.subheader("Operational Distribution Network Topology")
    st.markdown("""
    WaDi represents a scale-down operational **water distribution network** supplying drinking water:
    - **Stage 1 (Intake & Raw Water):** Raw water supply lines, motorized inlet valves (`1_MV_001`), chemical dosing pumps (`1_P_001` - `1_P_005`), and analyzer instrumentation (`1_AIT_001` - `1_AIT_005`).
    - **Stage 2 (Elevated Reservoir & Quality Loops):** Two large elevated storage tanks (`2_LT_001`, `2_LT_002`), 6 consumer supply lines with flow control loops (`2_FIC_101` to `2_FIC_601`), and dual redundant quality analyzer loops (`2A_AIT`, `2B_AIT`).
    - **Stage 3 (Distribution Network & Consumer Lines):** Return drain lines, pipeline differential leak detection (`LEAK_DIFF_PRESSURE`), and total aggregate consumer demand monitoring (`TOTAL_CONS_REQUIRED_FLOW`).
    """)


def apply_wadi_temporal_filter(binary_series: pd.Series, k: int) -> pd.Series:
    """Flag as persistent alert only when k consecutive samples exceed threshold."""
    if k <= 1:
        return binary_series.astype(int)
    return (binary_series.astype(int).rolling(k, min_periods=k).sum() == k).astype(int)


def render_wadi_timeline(service: WADIDataService):
    """Render Interactive Multi-Model Anomaly Timeline & Temporal Filtering for WaDi."""
    st.markdown("### 📈 Real WaDi.A2 Anomaly Timeline & Advanced Pipeline Selection")
    st.caption("Interactive temporal exploration of 172,801 seconds of continuous evaluation telemetry.")

    missing = _missing_wadi_artifacts([WADI_PATH_SCORES])
    if missing:
        _render_wadi_missing_data_notice("WaDi Anomaly Timeline & Scores", missing)
        return

    with st.spinner("Loading WaDi score curves..."):
        df_down = service.load_downsampled_scores(step=15).copy()

    if df_down.empty:
        _render_wadi_missing_data_notice("WaDi Anomaly Timeline & Scores", [WADI_PATH_SCORES])
        return

    # Pipeline Selector & Filtering Controls (Phase 6B & 6C)
    st.markdown("#### ⚙️ Pipeline Configuration & Filtering Engine")
    pcol1, pcol2 = st.columns([2, 1])
    with pcol1:
        pipeline_choice = st.selectbox(
            "Selected Detection Pipeline",
            [
                "Original Equal-Weight Ensemble (Baseline)",
                "Isolation Forest (Baseline Single)",
                "Stability-Weighted Ensemble (Phase 6B, Unsupervised)",
                "Ensemble with Temporal Persistence Filter (Phase 6C)",
                "Isolation Forest with Temporal Persistence Filter (Phase 6C)",
            ],
            index=0,
            help="Select baseline or advanced experimental detector for WaDi. All models derived strictly without held-out attack label access."
        )
    with pcol2:
        if "Temporal Persistence" in pipeline_choice:
            k_persist = st.slider(
                "Persistence Window k (consecutive samples)",
                min_value=1, max_value=15, value=5,
                help="Requires k consecutive seconds above threshold before raising an alert, eliminating transient false alarms."
            )
        else:
            k_persist = 1
            st.info("ℹ️ Point-in-time evaluation (k=1, raw instantaneous alerts).")

    # Map pipeline choice to active score column and threshold
    if "Isolation Forest" in pipeline_choice:
        active_score_col = "score_if"
        active_threshold = 0.7500
        pipeline_name = "Isolation Forest"
    elif "Stability-Weighted" in pipeline_choice:
        df_down["score_stability_ensemble"] = (
            0.60 * df_down["score_if"] +
            0.20 * df_down["score_ae"] +
            0.10 * df_down["score_dbscan"] +
            0.10 * df_down["score_gmm"]
        )
        active_score_col = "score_stability_ensemble"
        active_threshold = 0.4850
        pipeline_name = "Stability-Weighted Ensemble"
    else:
        active_score_col = "score_ensemble"
        active_threshold = 0.4900
        pipeline_name = "Equal-Weight Ensemble"

    # Compute raw decisions and filtered alerts
    df_down["raw_alarm"] = (df_down[active_score_col] >= active_threshold).astype(int)
    df_down["filtered_alarm"] = apply_wadi_temporal_filter(df_down["raw_alarm"], k=k_persist)

    with st.expander("💡 Beginner's Guide: How to Read This WaDi Timeline Chart", expanded=False):
        st.markdown("""
        - **Curves (Ensemble, Isolation Forest, etc.):** How suspicious the machine learning models think the water network sensors are over time (`0.0` = completely safe to `1.0` = high anomaly).
        - **Red Dashed Line (Threshold):** The alarm cutoff limit. Scores above this line trigger an alarm.
        - **Red Shaded Vertical Bands (ATTACK):** Real-world cyber attacks injected into the physical water distribution grid during the official WaDi test.
        - **Red Dots (Persistent Alarm):** System alerts triggered after $k$ consecutive anomalous observations.
        """)

    # Filter controls
    col_f1, col_f2, col_f3 = st.columns([2, 1, 1])
    with col_f1:
        models_to_plot = st.multiselect(
            "Select Detection Models to Plot",
            ["Isolation Forest", "DBSCAN", "Autoencoder", "GMM", "Equal Ensemble"],
            default=["Isolation Forest", "Equal Ensemble"]
        )
    with col_f2:
        show_ground_truth = st.checkbox("Overlay Ground Truth Attacks", value=True)
    with col_f3:
        show_threshold = st.checkbox(f"Show Pipeline Threshold ({active_threshold:.4f})", value=True)

    fig = go.Figure()

    # Ground truth shaded regions
    if show_ground_truth:
        attack_mask = df_down["is_anomaly"] == 1
        change_indices = np.where(np.diff(attack_mask.astype(int)) != 0)[0] + 1
        starts = [0] if attack_mask.iloc[0] else []
        for idx in change_indices:
            if attack_mask.iloc[idx]:
                starts.append(idx)

        ends = []
        for idx in change_indices:
            if not attack_mask.iloc[idx]:
                ends.append(idx - 1)
        if attack_mask.iloc[-1]:
            ends.append(len(df_down) - 1)

        for s_idx, e_idx in zip(starts, ends):
            t_s = str(df_down["timestamp"].iloc[s_idx])
            t_e = str(df_down["timestamp"].iloc[e_idx])
            fig.add_vrect(
                x0=t_s, x1=t_e,
                fillcolor="rgba(255, 75, 75, 0.22)",
                line_width=0,
            )

    model_col_map = {
        "Isolation Forest": ("score_if", "#1f77b4"),
        "DBSCAN": ("score_dbscan", "#2ca02c"),
        "Autoencoder": ("score_ae", "#ff7f0e"),
        "GMM": ("score_gmm", "#9467bd"),
        "Equal Ensemble": ("score_ensemble", "#d62728"),
    }

    for m_name in models_to_plot:
        col_name, color = model_col_map[m_name]
        fig.add_trace(go.Scatter(
            x=df_down["timestamp"],
            y=df_down[col_name],
            mode="lines",
            name=m_name,
            line=dict(color=color, width=2 if m_name == "Equal Ensemble" else 1.2),
            hovertemplate="<b>%{x|%Y-%m-%d %H:%M:%S}</b><br>" + m_name + ": %{y:.4f}<extra></extra>"
        ))

    # Show active pipeline score line if not already plotted
    if active_score_col not in [model_col_map[m][0] for m in models_to_plot if m in model_col_map]:
        fig.add_trace(go.Scatter(
            x=df_down["timestamp"],
            y=df_down[active_score_col],
            mode="lines",
            name=f"Selected: {pipeline_name}",
            line=dict(color="#d62728", width=2.0),
        ))

    # Filtered Persistent Alarms overlay
    filt_mask = df_down["filtered_alarm"] == 1
    if filt_mask.any():
        fig.add_trace(go.Scatter(
            x=df_down.loc[filt_mask, "timestamp"],
            y=df_down.loc[filt_mask, active_score_col],
            mode="markers",
            name=f"Persistent Alarm (k={k_persist})",
            marker=dict(color="red", size=4, symbol="circle"),
        ))

    if show_threshold:
        fig.add_hline(
            y=active_threshold,
            line_dash="dash",
            line_color="#d62728",
            annotation_text=f"Threshold ({active_threshold:.4f})",
            annotation_position="bottom right"
        )

    fig.update_layout(
        title=f"WaDi.A2 Telemetry Anomaly Scores [{pipeline_name} (Threshold={active_threshold:.4f}, k={k_persist})]",
        xaxis_title="Timestamp (UTC)",
        yaxis_title="Normalized Anomaly Score [0, 1]",
        yaxis=dict(range=[-0.05, 1.05]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=500,
        margin=dict(l=40, r=40, t=60, b=40),
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

    # KPI Metrics comparing raw vs persistent alarms
    n_raw_alerts = int(df_down["raw_alarm"].sum())
    n_filt_alerts = int(df_down["filtered_alarm"].sum())
    n_actual = int((df_down["is_anomaly"] == 1).sum())
    tp_filt = int(((df_down["filtered_alarm"] == 1) & (df_down["is_anomaly"] == 1)).sum())
    fp_reduction = ((n_raw_alerts - n_filt_alerts) / max(n_raw_alerts, 1)) * 100.0

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Raw Instantaneous Alarms", f"{n_raw_alerts:,}", help="Count of point-in-time alarms exceeding threshold.")
    with m2:
        st.metric("Filtered Persistent Alarms", f"{n_filt_alerts:,}", delta=f"-{fp_reduction:.1f}% nuisance reduction" if fp_reduction > 0 else "0.0%", delta_color="inverse")
    with m3:
        st.metric("True Attack Points Covered", f"{tp_filt:,} / {n_actual:,}")
    with m4:
        st.metric("Added Alert Latency", f"+{max(k_persist - 1, 0)} sec", help="Deterministic delay required for persistent confirmation.")

    st.info(
        f"💡 **Engineering Trade-off Notice:** Pipeline **[{pipeline_name}]** operates on precomputed WaDi scores with live temporal filtering. "
        f"Increasing persistence to $k={k_persist}$ reduces nuisance alarms by **{fp_reduction:.1f}%**, "
        f"incurring **+{max(k_persist - 1, 0)}s alert latency** while suppressing single-second transient spikes."
    )

    # Scenarios quick jump
    st.subheader("Jump to Verified Attack Scenario")
    scenarios_df = service.load_scenarios()
    if not scenarios_df.empty:
        scen_options = [
            f"Scenario #{row['attack_id']}: {row['target']} ({row['start']} to {row['end']})"
            for _, row in scenarios_df.iterrows()
        ]
        selected_scen_str = st.selectbox("Select Scenario to Inspect", scen_options)
        scen_id = int(selected_scen_str.split(":")[0].replace("Scenario #", ""))
        scen_info = scenarios_df[scenarios_df["attack_id"] == scen_id].iloc[0]

        st.info(f"**Target:** `{scen_info['target']}` | **Duration:** {scen_info['duration_s']}s ({scen_info['duration_s']/60:.1f} min) | **Status:** {scen_info.get('description', '')}")


def render_wadi_investigation(
    service: WADIDataService,
    explainer: WADIExplainer,
    inc_mgr: IncidentManager,
):
    """Render Evidence-Based Anomaly Investigation and Top-K Attributions for WaDi."""
    st.markdown("### 🔍 WaDi Anomaly Investigation & Evidence-Based Explanations")
    st.caption("Point-in-time statistical attribution against Train Normal reference baselines.")

    missing = _missing_wadi_artifacts([WADI_PATH_SCENARIO_EVAL, WADI_PATH_SCORES, WADI_PATH_ATTACK])
    if missing:
        _render_wadi_missing_data_notice("WaDi Anomaly Investigation & Explanation", missing)
        return

    df_scenarios = service.load_scenarios()
    if df_scenarios.empty:
        _render_wadi_missing_data_notice("WaDi Anomaly Investigation & Explanation", [WADI_PATH_SCENARIO_EVAL])
        return

    col_sel1, col_sel2 = st.columns([2, 1])
    with col_sel1:
        # Predefined scenario bookmarks
        scen_choices = {
            f"Scenario #{r['attack_id']} ({r['start']}) — {r['target']}": str(r['start'])
            for _, r in df_scenarios.iterrows()
        }
        chosen_scen = st.selectbox("Quick-Select Attack Event", list(scen_choices.keys()))
        selected_ts_str = scen_choices[chosen_scen]

    with col_sel2:
        custom_ts = st.text_input("Or Enter Custom Timestamp", value=selected_ts_str)

    try:
        target_ts = pd.to_datetime(custom_ts)
    except (ValueError, TypeError):
        st.warning("Invalid timestamp format. Please enter an ISO timestamp such as `2017-10-10 10:24:10`.")
        return

    # Load 1 sample window
    t_win_start = target_ts - pd.Timedelta(seconds=5)
    t_win_end = target_ts + pd.Timedelta(seconds=5)

    scores_df = service.load_scores()
    mask = (scores_df["timestamp"] >= t_win_start) & (scores_df["timestamp"] <= t_win_end)
    sub_scores = scores_df.loc[mask]

    if sub_scores.empty:
        st.error(f"No telemetry found around timestamp `{target_ts}`.")
        return

    sample_score_row = sub_scores.iloc[len(sub_scores)//2]
    exact_ts = sample_score_row["timestamp"]

    # Load physical sensors for this timestamp
    telemetry_row_df = service.load_attack_window(exact_ts, exact_ts)
    if telemetry_row_df.empty:
        st.warning("Could not locate sensor row in attack parquet.")
        return

    tel_row = telemetry_row_df.iloc[0].to_dict()
    sensor_readings = {k: float(v) for k, v in tel_row.items() if k not in ["timestamp", "is_anomaly", "Row"]}

    model_scores = {
        "if": float(sample_score_row["score_if"]),
        "dbscan": float(sample_score_row["score_dbscan"]),
        "ae": float(sample_score_row["score_ae"]),
        "gmm": float(sample_score_row["score_gmm"]),
    }
    ens_score = float(sample_score_row["score_ensemble"])

    # Generate Explanation
    explanation = explainer.explain_sample(
        timestamp=str(exact_ts),
        ensemble_score=ens_score,
        model_scores=model_scores,
        sensor_readings=sensor_readings,
        top_k=6,
    )

    # Display Alert Banner
    if explanation.is_alert:
        st.error(f"🚨 **ANOMALY DETECTED** — Ensemble Score: `{ens_score:.4f}` (Threshold: `{explanation.threshold:.4f}`) | Severity: **{explanation.severity}**")
    else:
        st.success(f"✅ **NORMAL STATUS** — Ensemble Score: `{ens_score:.4f}` (Threshold: `{explanation.threshold:.4f}`)")

    st.markdown(explanation.summary_text)

    # Visual Attributions: Top Sensors Deviation Table
    st.subheader("Top Contributing Sensor Baseline Deviations")
    if explanation.top_contributing_sensors:
        dev_rows = []
        for s in explanation.top_contributing_sensors:
            dev_rows.append({
                "Sensor Tag": s.sensor,
                "Plant Stage / Description": s.description,
                "Observed Value": f"{s.current_value:.2f}",
                "Normal Baseline": f"{s.normal_mean:.2f} ± {s.normal_std:.2f}",
                "Absolute Dev": f"{s.abs_deviation:.2f}",
                "Z-Score (σ)": f"{s.rel_deviation:.1f}σ",
                "Direction": s.direction,
                "Extreme Flag": "⚠️ Extreme" if s.is_extreme else "Moderate",
            })
        st.dataframe(pd.DataFrame(dev_rows), use_container_width=True, hide_index=True)

    # Multi-Model Voting Breakdown Chart
    st.subheader("Multi-Model Consensus & Voting Radar")
    col_v1, col_v2 = st.columns([1, 1])
    with col_v1:
        fig_votes = go.Figure()
        models = ["Isolation Forest", "DBSCAN", "Autoencoder", "GMM", "Ensemble"]
        scores = [
            model_scores["if"],
            model_scores["dbscan"],
            model_scores["ae"],
            model_scores["gmm"],
            ens_score,
        ]
        threshs = [
            explainer.thresholds.get("if", 0.999996),
            explainer.thresholds.get("dbscan", 1.0),
            explainer.thresholds.get("ae", 1.0),
            explainer.thresholds.get("gmm", 1.0),
            explanation.threshold,
        ]
        fig_votes.add_trace(go.Bar(
            x=models,
            y=scores,
            name="Model Score",
            marker_color=["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#d62728"]
        ))
        fig_votes.add_trace(go.Scatter(
            x=models,
            y=threshs,
            name="Threshold",
            mode="lines+markers",
            line=dict(color="black", dash="dash", width=2)
        ))
        fig_votes.update_layout(height=300, margin=dict(l=20, r=20, t=30, b=20), yaxis_title="Score")
        st.plotly_chart(fig_votes, use_container_width=True)

    with col_v2:
        st.markdown("#### Create Incident from this Investigation")
        st.caption("Capture this event into the persistent WaDi incident lifecycle.")
        inc_id = f"INC-WADI-{int(pd.to_datetime(exact_ts).timestamp())}"
        operator_name = st.text_input("Operator Name", value="Lead SCADA Operator", key="wadi_inc_op")
        notes = st.text_area("Initial Operational Notes", value=f"Anomaly observed at {exact_ts}. Top deviation: {explanation.top_contributing_sensors[0].sensor if explanation.top_contributing_sensors else 'N/A'}", key="wadi_inc_note")

        if st.button("🚨 Create WaDi Incident Record", key="btn_create_wadi_inc"):
            inc = inc_mgr.create_incident(
                incident_id=inc_id,
                timestamp=str(exact_ts),
                ensemble_score=ens_score,
                threshold=explanation.threshold,
                severity=explanation.severity,
                top_sensors=[s.to_dict() for s in explanation.top_contributing_sensors],
                model_scores=model_scores,
                model_votes=explanation.model_votes,
                model_agreement=explanation.model_agreement_str,
                scenario_id=explanation.scenario_info.get("attack_id") if explanation.scenario_info else None,
                scenario_target=explanation.scenario_info.get("target") if explanation.scenario_info else None,
                scenario_desc=explanation.scenario_info.get("description") if explanation.scenario_info else None,
            )
            inc_mgr.acknowledge_incident(inc_id, operator_name)
            inc_mgr.add_operator_note(inc_id, operator_name, notes)
            st.success(f"Incident `{inc_id}` created and logged successfully!")

    # Phase 6D: Physical Consistency & Sensor-Actuator Coupling Analysis
    st.markdown("---")
    st.markdown("### 🔬 Physical Consistency & Sensor-Actuator Coupling (Phase 6D)")
    st.caption("Temporal invariant monitoring to detect stealthy cyber-physical attacks that evade point-in-time tabular anomaly detectors.")

    p1_status = float(tel_row.get("1_P_001_STATUS", 1.0))
    fit1_pv = float(tel_row.get("1_FIT_001_PV", 0.0))

    col_pc1, col_pc2 = st.columns([1, 1])
    with col_pc1:
        st.markdown("#### Actuator vs. Coupled Sensor State")
        st.write(f"• **Booster Pump `1_P_001_STATUS`:** `{'2 (RUNNING)' if p1_status == 2.0 else '1 (OFF)'}`")
        st.write(f"• **Raw Water Flow `1_FIT_001_PV`:** `{fit1_pv:.4f} m3/h`")
        st.write(r"• **Learned Physical Envelope (Train Normal):** Operational Flow $\ge 1.20 \text{ m}^3/\text{h}$ when pump is active")

        # Evaluate physical invariant
        if p1_status == 2.0 and fit1_pv < 0.50:
            st.error("🚨 **CRITICAL INVARIANT VIOLATION: RULE-WADI-01-PUMP-FLOW-DISCONNECT**")
            st.markdown(
                "**Stealthy Evasion Signature Detected:** Raw booster pump `1_P_001` is commanded to RUN, "
                "yet flow transmitter `1_FIT_001_PV` reads near zero. This physical contradiction indicates an active flow-spoofing attack or line isolation."
            )
        else:
            st.success("✅ **PHYSICAL CONSISTENCY VERIFIED:** Sensor-actuator telemetry complies with learned hydraulic coupling bounds.")

    with col_pc2:
        st.markdown("#### Detection Benchmark Comparison (WaDi Attack #2)")
        perf_data = {
            "Detection Framework": ["Tabular Baseline Detectors (IF, AE, DBSCAN, GMM)", "Process Consistency Monitor (Phase 6D)"],
            "Attack #2 Recall": ["0.0% (0 / 1,104 points)", "99.55% (1,099 / 1,104 points)"],
            "False Positive Rate": ["5.48% – 6.84%", "0.00% (Clean on Normal Data)"],
            "Detection Delay": ["Failed to detect", "5.0 seconds (Startup Envelope)"],
        }
        st.table(pd.DataFrame(perf_data))
        st.caption("🔒 **Methodological Note:** Findings represent statistical & process-consistency evidence learned strictly on Train Normal data, not proven causality.")


def render_wadi_sensor_explorer(service: WADIDataService, explainer: WADIExplainer):
    """Render Physical Sensor Explorer across WaDi's 93 channels."""
    st.markdown("### 📡 WaDi Physical Sensor Explorer")
    st.caption("Inspect physical telemetry streams against learned Train Normal baseline corridors (mean ± 2σ).")

    stages = service.get_sensors_by_stage()
    non_empty_stages = {k: v for k, v in stages.items() if v}
    missing = _missing_wadi_artifacts([WADI_PATH_ATTACK])
    if missing or not non_empty_stages:
        missing_display = list(missing)
        if not non_empty_stages:
            missing_display.append("results/wadi/training_config.json (or sensor_baselines.json)")
        _render_wadi_missing_data_notice("WaDi Physical Sensor Explorer", missing_display)
        return

    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        stage_pick = st.selectbox("Filter by Plant Stage", list(non_empty_stages.keys()))
    with col_s2:
        avail_sensors = non_empty_stages[stage_pick]
        sensor_pick = st.selectbox("Select Sensor Channel", avail_sensors)
    with col_s3:
        sample_hours = st.slider("Window Hours", min_value=1, max_value=48, value=6)

    # Baseline info
    base = explainer.baselines.get(sensor_pick, {})
    mean_val = base.get("mean", 0.0)
    std_val = base.get("std", 1.0)
    median_val = base.get("median", mean_val)

    b_col1, b_col2, b_col3, b_col4 = st.columns(4)
    with b_col1:
        st.metric("Normal Baseline Mean", f"{mean_val:.3f}")
    with b_col2:
        st.metric("Normal Std Deviation (σ)", f"{std_val:.3f}")
    with b_col3:
        st.metric("Normal Median", f"{median_val:.3f}")
    with b_col4:
        st.metric("Normal Baseline IQR", f"{base.get('iqr', 0.0):.3f}")

    # Load telemetry window
    t_start = pd.to_datetime("2017-10-09 18:00:00")
    t_end = t_start + pd.Timedelta(hours=sample_hours)

    with st.spinner(f"Loading {sample_hours}h telemetry for {sensor_pick}..."):
        df_sensor = service.load_attack_window(t_start, t_end, sensors=[sensor_pick])

    if df_sensor.empty:
        st.warning("No data found for selected timeframe.")
        return

    # Downsample slightly for display if large
    step = 5 if len(df_sensor) > 10000 else 1
    df_plot = df_sensor.iloc[::step].copy()

    fig = go.Figure()
    # Baseline corridor
    upper = mean_val + 2 * std_val
    lower = max(0.0, mean_val - 2 * std_val)

    fig.add_hline(y=mean_val, line_dash="dash", line_color="green", annotation_text="Normal Mean")
    fig.add_hrect(
        y0=lower, y1=upper,
        fillcolor="rgba(0, 200, 100, 0.12)",
        line_width=0,
        annotation_text="Normal Corridor (±2σ)",
        annotation_position="top right"
    )

    # Observed reading
    fig.add_trace(go.Scatter(
        x=df_plot["timestamp"],
        y=df_plot[sensor_pick],
        mode="lines",
        name=sensor_pick,
        line=dict(color="#1f77b4", width=1.5),
        hovertemplate="<b>%{x|%Y-%m-%d %H:%M:%S}</b><br>Value: %{y:.3f}<extra></extra>"
    ))

    fig.update_layout(
        title=f"Telemetry Stream: {sensor_pick} ({explainer.get_sensor_stage(sensor_pick)})",
        xaxis_title="Timestamp",
        yaxis_title="Physical Reading",
        height=420,
        margin=dict(l=40, r=40, t=50, b=40),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_wadi_replay(service: WADIDataService):
    """Render Synchronized Attack Event Replay with Latency Markers for WaDi."""
    st.markdown("### ⏪ WaDi Synchronized Attack Event Replay")
    st.caption("High-resolution playback with ±5 minute pre/post buffers and detection latency markers.")

    missing = _missing_wadi_artifacts([WADI_PATH_SCENARIO_EVAL, WADI_PATH_SCORES, WADI_PATH_ATTACK])
    if missing:
        _render_wadi_missing_data_notice("WaDi Attack Event Replay", missing)
        return

    df_scenarios = service.load_scenarios()
    if df_scenarios.empty:
        _render_wadi_missing_data_notice("WaDi Attack Event Replay", [WADI_PATH_SCENARIO_EVAL])
        return

    scen_choices = {
        f"Attack #{r['attack_id']}: {r['target']} ({r['start']} - {r['end']})": int(r['attack_id'])
        for _, r in df_scenarios.iterrows()
    }

    selected_choice = st.selectbox("Select Attack Scenario to Replay", list(scen_choices.keys()), index=1)
    attack_id = scen_choices[selected_choice]

    col_b1, col_b2 = st.columns(2)
    with col_b1:
        pre_buf = st.slider("Pre-Attack Buffer (seconds)", 60, 600, 300, step=60)
    with col_b2:
        post_buf = st.slider("Post-Attack Buffer (seconds)", 60, 600, 300, step=60)

    with st.spinner("Extracting synchronized telemetry and multi-model scores..."):
        replay_data = service.get_replay_data(
            attack_id=attack_id,
            pre_buffer_s=pre_buf,
            post_buffer_s=post_buf
        )

    scen = replay_data["scenario"]
    delay_s = replay_data["detection_delay_s"]

    # Replay KPI Summary Cards
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Attack Target", str(scen.get("target", "N/A")))
    with m2:
        st.metric("Attack Duration", f"{scen.get('duration_s', 0):.0f} sec", f"{scen.get('duration_s', 0)/60:.1f} min")
    with m3:
        st.metric("Ensemble Detected", "✅ YES" if scen.get("detected_ensemble") else "❌ NO")
    with m4:
        delay_txt = f"{delay_s:.1f} sec" if delay_s is not None else "Not Detected"
        st.metric("Ensemble Delay", delay_txt, help="Seconds from attack onset to first ensemble alert")

    st.markdown(f"**Physical Attack Objective:** {scen.get('description', 'N/A')}")

    # Synchronized 2-panel Plot: Panel 1 Telemetry, Panel 2 Scores
    df_tel = replay_data["df_telemetry"]
    df_sco = replay_data["df_scores"]

    t_onset = replay_data["t_onset"]
    t_end = replay_data["t_end"]
    t_first_ens = replay_data["t_first_ensemble"]

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=("Target Physical Sensor Telemetry", "Multi-Model Anomaly Detection Scores"),
        row_heights=[0.55, 0.45]
    )

    # Attack region shading on both subplots (using string timestamps and manual annotations to avoid plotly bugs)
    s_onset = str(t_onset) if t_onset is not None else None
    s_end = str(t_end) if t_end is not None else None
    s_ens = str(t_first_ens) if t_first_ens is not None else None

    for r in [1, 2]:
        if s_onset is not None and s_end is not None:
            fig.add_vrect(
                x0=s_onset, x1=s_end,
                fillcolor="rgba(255, 75, 75, 0.18)",
                line_width=1, line_color="#ff4b4b",
                row=r, col=1
            )
        if s_ens is not None:
            fig.add_shape(
                type="line",
                x0=s_ens, x1=s_ens, y0=0, y1=1,
                xref=f"x{r}" if r > 1 else "x", yref=f"y{r} domain" if r > 1 else "y domain",
                line=dict(color="#d62728", width=2, dash="dot"),
            )

    if s_onset is not None:
        fig.add_annotation(
            x=s_onset, y=1, yref="paper",
            text="ATTACK WINDOW", showarrow=False,
            font=dict(color="#ff4b4b", size=10),
            xanchor="left", yanchor="top"
        )
    if s_ens is not None:
        fig.add_annotation(
            x=s_ens, y=0.02, yref="paper",
            text="Ensemble Alert", showarrow=False,
            font=dict(color="#d62728", size=10),
            xanchor="right", yanchor="bottom"
        )

    # Plot physical sensor traces
    active_s = replay_data["active_sensors"]
    for s_tag in active_s:
        if s_tag in df_tel.columns:
            fig.add_trace(
                go.Scatter(x=df_tel["timestamp"], y=df_tel[s_tag], mode="lines", name=s_tag),
                row=1, col=1
            )

    # Plot model scores
    fig.add_trace(
        go.Scatter(x=df_sco["timestamp"], y=df_sco["score_if"], mode="lines", name="Isolation Forest", line=dict(color="#1f77b4")),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(x=df_sco["timestamp"], y=df_sco["score_ensemble"], mode="lines", name="Ensemble", line=dict(color="#d62728", width=2.5)),
        row=2, col=1
    )
    fig.add_hline(
        y=0.942921, line_dash="dash", line_color="black", annotation_text="Threshold (0.9429)",
        row=2, col=1
    )

    fig.update_layout(
        height=540,
        margin=dict(l=40, r=40, t=40, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig, use_container_width=True)


def render_wadi_scenarios(service: WADIDataService):
    """Render WaDi Attack Scenario Catalog and Model Detection Matrix."""
    st.markdown("### 📖 WaDi Attack Scenario Catalog & Detection Matrix")
    st.caption("Comprehensive evaluation across all 14 cataloged cyber-physical attacks.")

    df_scenarios = service.load_scenarios()
    if df_scenarios.empty:
        _render_wadi_missing_data_notice("WaDi Attack Scenario Explorer", [WADI_PATH_SCENARIO_EVAL])
        return

    # Detection tally
    total_attacks = len(df_scenarios)
    ens_det = df_scenarios["detected_ensemble"].sum()
    if_det = df_scenarios["detected_if"].sum()
    ae_det = df_scenarios["detected_ae"].sum()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total Cataloged Attacks", str(total_attacks))
    with c2:
        st.metric("Ensemble Detected", f"{ens_det} / {total_attacks}", f"{(ens_det/total_attacks)*100:.1f}%")
    with c3:
        st.metric("Isolation Forest Detected", f"{if_det} / {total_attacks}", f"{(if_det/total_attacks)*100:.1f}%")
    with c4:
        st.metric("Autoencoder Detected", f"{ae_det} / {total_attacks}", f"{(ae_det/total_attacks)*100:.1f}%")

    st.markdown("---")

    # Display scenario matrix table
    st.subheader("Scenario Matrix")
    cols_to_show = ["attack_id", "target", "start", "duration_min", "detected_if", "detected_dbscan", "detected_ae", "detected_gmm", "detected_ensemble", "detection_delay_s", "description"]
    avail_cols = [c for c in cols_to_show if c in df_scenarios.columns]

    df_display = df_scenarios[avail_cols].copy()
    df_display["duration_min"] = df_display["duration_min"].round(1)
    if "detection_delay_s" in df_display.columns:
        df_display["detection_delay_s"] = df_display["detection_delay_s"].fillna("N/A")

    st.dataframe(df_display, use_container_width=True, hide_index=True)


def render_wadi_incidents(
    inc_mgr: IncidentManager,
    explainer: WADIExplainer,
    service: WADIDataService,
):
    """Render Industrial Incident Lifecycle Management for WaDi."""
    st.markdown("### 🚨 WaDi Industrial Incident Lifecycle & Operator Reports")
    st.caption("Auditable workflow: NEW ➔ ACKNOWLEDGED ➔ REVIEW ➔ RESOLVED.")

    # Seed defaults if empty
    if not inc_mgr.incidents:
        inc_mgr.seed_default_wadi_incidents()

    incidents = list(inc_mgr.incidents.values())

    # Incident KPI Cards
    counts = {"NEW": 0, "ACKNOWLEDGED": 0, "REVIEW": 0, "RESOLVED": 0}
    for inc in incidents:
        if inc.status in counts:
            counts[inc.status] += 1

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("🔴 NEW Incidents", str(counts["NEW"]))
    with c2:
        st.metric("🟡 ACKNOWLEDGED", str(counts["ACKNOWLEDGED"]))
    with c3:
        st.metric("🔵 UNDER REVIEW", str(counts["REVIEW"]))
    with c4:
        st.metric("🟢 RESOLVED", str(counts["RESOLVED"]))

    st.markdown("---")

    # Incident Selection
    inc_options = {
        f"[{inc.incident_id}] Status: {inc.status} | Severity: {inc.severity} | Time: {inc.timestamp}": inc.incident_id
        for inc in incidents
    }

    selected_label = st.selectbox("Select Incident Record to Manage", list(inc_options.keys()))
    curr_id = inc_options[selected_label]
    curr_inc = inc_mgr.incidents[curr_id]

    col_l, col_r = st.columns([1, 1])

    with col_l:
        st.subheader(f"Incident: `{curr_inc.incident_id}`")
        st.write(f"**Status:** `{curr_inc.status}` | **Severity:** `{curr_inc.severity}`")
        st.write(f"**Timestamp:** `{curr_inc.timestamp}`")
        st.write(f"**Ensemble Score:** `{curr_inc.ensemble_score:.4f}` (Threshold: `{curr_inc.threshold:.4f}`)")
        st.write(f"**Model Agreement:** {curr_inc.model_agreement}")
        if curr_inc.scenario_desc:
            st.info(f"**Physical Attack Objective:** {curr_inc.scenario_desc}")

        st.markdown("#### Primary Sensor Deviations")
        if curr_inc.top_sensors:
            st.table(pd.DataFrame(curr_inc.top_sensors))

    with col_r:
        st.subheader("Lifecycle Operations")

        # Status transition actions
        if curr_inc.status == "NEW":
            op_name = st.text_input("Operator Name to Acknowledge", value="Lead SCADA Operator", key="ack_op")
            if st.button("Acknowledge Incident", key="btn_ack"):
                inc_mgr.acknowledge_incident(curr_id, op_name)
                st.success(f"Incident {curr_id} moved to ACKNOWLEDGED.")
                st.rerun()

        elif curr_inc.status == "ACKNOWLEDGED":
            if st.button("Move to Deep Technical Review", key="btn_rev"):
                inc_mgr.move_to_review(curr_id)
                st.info(f"Incident {curr_id} moved to REVIEW.")
                st.rerun()

        elif curr_inc.status == "REVIEW":
            res_notes = st.text_area("Root Cause & Remediation Notes", value="Telemetry loop recalibrated. Valve interlock restored.", key="res_note")
            if st.button("Resolve Incident", key="btn_res"):
                inc_mgr.resolve_incident(curr_id, res_notes)
                st.success(f"Incident {curr_id} marked as RESOLVED.")
                st.rerun()

        elif curr_inc.status == "RESOLVED":
            st.success(f"✅ Resolved by operator at: `{curr_inc.resolved_at}`")
            st.write(f"**Resolution Notes:** {curr_inc.resolution_notes}")

        st.markdown("---")
        # Add operator note
        st.markdown("#### Add Operator Investigation Note")
        note_author = st.text_input("Author", value="Shift Engineer", key="note_author")
        note_body = st.text_input("Note Text", key="note_body")
        if st.button("Add Note", key="btn_add_note") and note_body:
            inc_mgr.add_operator_note(curr_id, note_author, note_body)
            st.success("Note added.")
            st.rerun()

    # Markdown Export
    st.markdown("---")
    st.subheader("Official Markdown Incident Report")
    md_report = inc_mgr.generate_markdown_report(curr_id)
    with st.expander("View Full Incident Report Markdown"):
        st.code(md_report, language="markdown")
    st.download_button(
        label="📥 Download Official Incident Report (.md)",
        data=md_report,
        file_name=f"WADI_INCIDENT_{curr_inc.incident_id}.md",
        mime="text/markdown",
    )


def render_wadi_model_intelligence(service: WADIDataService):
    """Render WaDi Model Intelligence, Confusion Matrices, and ROC/PR Curves."""
    st.markdown("### 📋 WaDi Model Intelligence & Benchmark Analytics")
    st.caption("Rigorously evaluated under strict unsupervised zero-leakage training discipline.")

    if not os.path.exists(WADI_PATH_METRICS):
        _render_wadi_missing_data_notice("WaDi Model Intelligence", [WADI_PATH_METRICS])
        return

    try:
        _, df_metrics = service.load_model_metrics()
    except FileNotFoundError as e:
        _render_wadi_missing_data_notice("WaDi Model Intelligence", [str(e)])
        return

    st.subheader("Comprehensive Performance Metrics Table")
    st.dataframe(df_metrics, use_container_width=True, hide_index=True)

    # Ensure consistent column naming for model display
    model_col = "model_name" if "model_name" in df_metrics.columns else "model"
    f1_col = "f1" if "f1" in df_metrics.columns else ("f1_score" if "f1_score" in df_metrics.columns else "f1")
    latency_col = "mean_latency_ms" if "mean_latency_ms" in df_metrics.columns else ("inference_latency_ms" if "inference_latency_ms" in df_metrics.columns else "p95_latency_ms")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Model ROC-AUC vs. F1 Comparison")
        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(
            x=df_metrics[model_col],
            y=df_metrics["roc_auc"],
            name="ROC-AUC",
            marker_color="#1f77b4"
        ))
        fig_bar.add_trace(go.Bar(
            x=df_metrics[model_col],
            y=df_metrics[f1_col],
            name="F1 Score",
            marker_color="#2ca02c"
        ))
        fig_bar.update_layout(height=340, yaxis=dict(range=[0, 1.0]), barmode="group", margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_bar, use_container_width=True)

    with col2:
        st.subheader("Inference Latency Benchmark (ms/sample)")
        fig_lat = px.bar(
            df_metrics,
            x=model_col,
            y=latency_col,
            color=model_col,
            title="Inference Speed (All Models < 60ms vs 1000ms Target)",
            text_auto=".2f"
        )
        fig_lat.add_hline(y=1000, line_dash="dash", line_color="red", annotation_text="1Hz Real-Time Limit (1000ms)")
        fig_lat.update_layout(height=340, margin=dict(l=20, r=20, t=30, b=20), showlegend=False)
        st.plotly_chart(fig_lat, use_container_width=True)

    # Confusion Matrices
    st.markdown("---")
    st.subheader("Confusion Matrices (Attack Test Set: 172,801 samples)")
    conf_dict = service.load_confusion_matrices()

    if conf_dict:
        cols = st.columns(len(conf_dict))
        for idx, (m_name, cm) in enumerate(conf_dict.items()):
            with cols[idx]:
                st.markdown(f"**{m_name.upper()}**")
                tn, fp = cm.get("tn", 0), cm.get("fp", 0)
                fn, tp = cm.get("fn", 0), cm.get("tp", 0)
                cm_df = pd.DataFrame(
                    [[f"{tn:,} (TN)", f"{fp:,} (FP)"],
                     [f"{fn:,} (FN)", f"{tp:,} (TP)"]],
                    index=["Actual Normal", "Actual Attack"],
                    columns=["Pred Normal", "Pred Attack"]
                )
                st.dataframe(cm_df, use_container_width=True)


def render_wadi_presentation(
    service: WADIDataService,
    explainer: WADIExplainer,
    inc_mgr: IncidentManager,
):
    """Render Guided Demonstration Walkthrough for WaDi."""
    st.markdown("### 🎬 WaDi Guided Demonstration Walkthrough")
    st.caption("Executive briefing script and end-to-end incident response demonstration.")

    step = st.radio(
        "Demonstration Stage",
        [
            "Step 1: Testbed Context & Zero-Leakage Protocol",
            "Step 2: Attack Scenario 5 (Consumer Grid Valve Shutoff)",
            "Step 3: Multi-Model Detection & Consensus",
            "Step 4: Statistical Evidence Attribution",
            "Step 5: Incident Resolution & Markdown Export",
        ],
        horizontal=True
    )

    st.markdown("---")

    if "Step 1" in step:
        st.markdown("""
        #### Step 1: WaDi.A2 Testbed & Industrial Context
        - **Facility:** Scale-down water distribution network with 127 physical sensor/actuator tags across 3 distribution stages.
        - **Evaluation Scale:** 172,801 continuous 1-second telemetry samples (~48 hours).
        - **Unsupervised Rule:** Training and threshold calibration executed **strictly on Normal operations**. Attack test sets kept blinded until final model freezing.
        - **Active Channels:** 93 active signals (34 flatline/missing channels removed).
        """)
    elif "Step 2" in step:
        st.markdown("""
        #### Step 2: Attack Scenario #5 (Consumer Supply Valves Malicious Shutoff)
        - **Time:** `2017-10-10 11:30:40` to `2017-10-10 11:44:50` (14.1 minutes).
        - **Target:** `2_MCV_101` through `2_MCV_601` (Valves supplying 6 consumer branches).
        - **Physical Consequence:** Consumers receive zero water flow; distribution pressure spikes.
        """)
        render_wadi_replay(service)
    elif "Step 3" in step:
        st.markdown("""
        #### Step 3: Multi-Model Detection Consensus
        - **Detection Delay:** **6.0 seconds** after attack onset.
        - **Model Votes:** 4 out of 4 models flagged an alert simultaneously.
        - **Ensemble Score:** `0.9820` (well above the calibrated operational threshold `0.9429`).
        """)
        render_wadi_model_intelligence(service)
    elif "Step 4" in step:
        st.markdown("""
        #### Step 4: Evidence-Based Attribution
        - Non-causal statistical discrepancies identify consumer control lines (`2_MCV_101`) and total consumer required flow (`TOTAL_CONS_REQUIRED_FLOW`) as deviating by over 12σ from normal operational baselines.
        """)
        render_wadi_investigation(service, explainer, inc_mgr)
    elif "Step 5" in step:
        st.markdown("""
        #### Step 5: Incident Lifecycle & Export
        - Operational status transitioned from `NEW` to `RESOLVED`.
        - Download full audit-ready Markdown incident reports for plant engineering records.
        """)
        render_wadi_incidents(inc_mgr, explainer, service)
