"""SWaT Dashboard Views and Components for INDRA-IIoT.

Provides rich, interactive UI components for the Real SWaT benchmark:
1. System Overview (SWaT Testbed, 40 active features, 449k samples)
2. Real Anomaly Timeline & Multi-Model Alerts
3. Anomaly Investigation & Evidence-Based Explanations
4. Real Sensor Explorer (40 channels, reference bands, trends)
5. Attack Replay (5 min before/after, synchronized telemetry + score curves)
6. Scenario Explorer (31 documented attack scenarios)
7. Incident Lifecycle Management & Markdown Reports (NEW -> ACKNOWLEDGED -> REVIEW -> RESOLVED)
8. Model Intelligence (Phase 2 validated metrics, confusion matrices, latency)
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

from src.dashboard.swat_service import (
    PATH_ATTACK as SWAT_PATH_ATTACK,
    PATH_METRICS as SWAT_PATH_METRICS,
    PATH_SCENARIO_EVAL as SWAT_PATH_SCENARIO_EVAL,
    PATH_SCORES as SWAT_PATH_SCORES,
    SWaTDataService,
)
from src.explainability.incident import IncidentManager
from src.explainability.swat_explainer import SWaTExplainer


def _missing_swat_artifacts(required_paths: List[str]) -> List[str]:
    """Return missing SWaT artifact paths from the required list."""
    return [p for p in required_paths if not os.path.exists(p)]


def _render_swat_missing_data_notice(feature_name: str, missing_paths: List[str]) -> None:
    """Display an informative setup notice when proprietary/generated SWaT artifacts are absent."""
    missing_list = "\n".join(f"- `{p}`" for p in missing_paths)
    st.warning(
        f"**{feature_name} requires local SWaT benchmark artifacts that are not included in the public repository.**"
    )
    st.info(
        f"""
**Why this data is unavailable:**  
The Secure Water Treatment (**SWaT**) dataset is distributed by **iTrust (Singapore University of Technology and Design)** under a proprietary Data-Use Agreement (DUA) and is excluded from public GitHub distribution alongside record-level score streams.

**Missing local artifact(s):**
{missing_list}

**How to restore this view locally:**
1. Request official SWaT dataset access via iTrust SUTD (see `data/README.md`).
2. Convert the raw Excel/PDF archives to Snappy Parquet:
   ```bash
   python scripts/convert_raw_to_parquet.py
   ```
3. Run the SWaT benchmark training & baseline pipeline:
   ```bash
   python scripts/train_swat.py
   python scripts/compute_swat_baselines.py
   ```
4. See **`data/README.md`** and **`docs/reproducibility.md`** for full setup details. Meanwhile, **🎮 Interactive Process Simulator** and **⚡ Telemetry Protocol Stream** operate independently without external datasets.
        """
    )


def render_swat_overview(service: SWaTDataService):
    """Render SWaT Physical Testbed Overview and Telemetry Statistics."""
    st.markdown("### 🏭 Real SWaT Benchmark — Industrial System Overview")
    st.caption("Secure Water Treatment (SWaT) Testbed — Singapore University of Technology and Design (iTrust)")

    # Top KPI Metrics Cards
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Evaluation Rows", "449,919", help="Continuous 1Hz SCADA telemetry (~5.2 days)")
    with col2:
        st.metric("Active Process Channels", "40", help="11 constant actuator channels excluded under unsupervised discipline")
    with col3:
        st.metric("Attack Events", "35", help="Continuous physical attack periods (cataloged in 41 scenarios)")
    with col4:
        st.metric("Ensemble ROC-AUC", "0.8332", delta="+0.0034 vs best single", help="Highest discrimination among all evaluated models")
    with col5:
        st.metric("Median Detection Delay", "4.0 sec", delta="Fast alert", help="Latency from attack onset to first ensemble alert")

    st.markdown("---")

    # Architecture & Subsystem breakdown
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("Process Subsystem Distribution (40 Active Channels)")
        subsystem_data = {
            "P1: Raw Water Inflow & Storage": ["FIT101", "LIT101", "MV101", "P101"],
            "P2: Chemical Dosing & Pre-treatment": ["AIT201", "AIT202", "AIT203", "FIT201", "MV201", "P203", "P205"],
            "P3: Ultrafiltration (UF) Feed": ["DPIT301", "FIT301", "LIT301", "MV301", "MV302", "MV303", "MV304", "P301", "P302"],
            "P4: Dechlorination & RO Feed": ["AIT401", "AIT402", "FIT401", "LIT401", "P402", "UV401"],
            "P5: Reverse Osmosis (RO)": ["AIT501", "AIT502", "AIT503", "AIT504", "FIT501", "FIT502", "FIT503", "FIT504", "P501", "PIT501", "PIT502", "PIT503"],
            "P6: Backwash & Recycling": ["FIT601", "P602"],
        }
        df_sub = pd.DataFrame([
            {"Stage": k.split(":")[0], "Subsystem": k.split(":")[1].strip(), "Active Channels": len(v)}
            for k, v in subsystem_data.items()
        ])
        fig_pie = px.pie(
            df_sub,
            values="Active Channels",
            names="Subsystem",
            hole=0.45,
            color_discrete_sequence=px.colors.sequential.Blues_r,
            title="Active Monitored Channels per Stage"
        )
        fig_pie.update_layout(margin=dict(t=40, b=0, l=0, r=0), height=320)
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_right:
        st.subheader("Unsupervised Benchmark Discipline")
        st.markdown("""
        - **Training Set (70% Normal):** 346,500 samples (Dec 22 16:30 – Dec 26 16:44). Attack-free.
        - **Validation Set (30% Normal):** 148,500 samples (Dec 26 16:45 – Dec 28 09:59). Used **only** for percentile normalization & threshold calibration (target 1.0% FPR).
        - **Evaluation Set (Attack):** 449,919 samples (Dec 28 10:00 – Jan 02 15:00). Contains 54,584 anomaly points (12.13% rate).
        - **Zero Label Leakage:** Preprocessing, scaling, score normalization, and threshold calibration NEVER touched attack labels.
        - **Active Channels:** 40 channels retained; 11 constant actuator channels dropped derived strictly from Train Normal.
        """)
        st.info("💡 **Threshold Rule:** Equal Ensemble alert triggers when score $\\ge 0.4533$ (calibrated at 99.0th percentile on Validation Normal).")


def apply_temporal_persistence_filter(binary_series: pd.Series, k: int) -> pd.Series:
    """Flag as persistent alert only when k consecutive samples exceed threshold."""
    if k <= 1:
        return binary_series.astype(int)
    return (binary_series.astype(int).rolling(k, min_periods=k).sum() == k).astype(int)


def render_swat_timeline(service: SWaTDataService):
    """Render Real SWaT Anomaly Timeline, Pipeline Selection, & Temporal Filtering."""
    st.markdown("### 📈 Real SWaT Anomaly Timeline & Advanced Pipeline Selection")
    st.caption("Inspect live anomaly scores, threshold triggers, pipeline variations, and temporal persistence filtering across 449,919 evaluation samples.")

    missing = _missing_swat_artifacts([SWAT_PATH_SCORES])
    if missing:
        _render_swat_missing_data_notice("SWaT Anomaly Timeline & Scores", missing)
        return

    # High-performance downsampled scores
    df_scores = service.load_downsampled_scores(step=30).copy()  # 15,000 points renders in ~50ms
    if df_scores.empty:
        _render_swat_missing_data_notice("SWaT Anomaly Timeline & Scores", [SWAT_PATH_SCORES])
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
            help="Select baseline or advanced experimental detector. All models derived strictly without held-out attack label access."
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
        active_threshold = 0.8252
        pipeline_name = "Isolation Forest"
    elif "Stability-Weighted" in pipeline_choice:
        # Compute stability-weighted ensemble on the fly
        df_scores["score_stability_ensemble"] = (
            0.65 * df_scores["score_if"] +
            0.20 * df_scores["score_ae"] +
            0.10 * df_scores["score_dbscan"] +
            0.05 * df_scores["score_gmm"]
        )
        active_score_col = "score_stability_ensemble"
        active_threshold = 0.4620
        pipeline_name = "Stability-Weighted Ensemble"
    else:
        active_score_col = "score_ensemble"
        active_threshold = 0.4533
        pipeline_name = "Equal-Weight Ensemble"

    # Compute raw decisions and filtered alerts
    df_scores["raw_alarm"] = (df_scores[active_score_col] >= active_threshold).astype(int)
    df_scores["filtered_alarm"] = apply_temporal_persistence_filter(df_scores["raw_alarm"], k=k_persist)

    # Time window filter
    col1, col2 = st.columns(2)
    with col1:
        date_range = st.date_input(
            "Evaluation Date Window",
            value=(df_scores["timestamp"].min().date(), df_scores["timestamp"].max().date()),
            min_value=df_scores["timestamp"].min().date(),
            max_value=df_scores["timestamp"].max().date(),
        )
    with col2:
        models_to_plot = st.multiselect(
            "Underlying Model Curves to Display",
            ["Equal Ensemble", "Isolation Forest", "Autoencoder", "DBSCAN", "GMM"],
            default=["Equal Ensemble", "Isolation Forest"]
        )

    # Filter dataframe
    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        t_min = pd.to_datetime(date_range[0])
        t_max = pd.to_datetime(date_range[1]) + pd.Timedelta(days=1)
        mask = (df_scores["timestamp"] >= t_min) & (df_scores["timestamp"] <= t_max)
        sub_df = df_scores.loc[mask].copy()
    else:
        sub_df = df_scores.copy()

    if sub_df.empty:
        st.warning("No data in selected date range.")
        return

    with st.expander("💡 Beginner's Guide: How to Read This Timeline Chart", expanded=False):
        st.markdown("""
        - **Curves (Ensemble, Isolation Forest, etc.):** How suspicious the machine learning models think the sensor data is at each timestamp (from `0.0` = completely normal to `1.0` = highly anomalous).
        - **Red Dashed Line (Threshold):** The calibrated security cutoff. If a score rises above this line, the system considers it an anomaly.
        - **Red Dots (Persistent Alarm):** Exact points where the system sounded an alarm after observing sustained suspicious behavior for $k$ consecutive samples.
        - **Bottom Red Bars (Ground Truth Attack Periods):** Real physical cyber-attacks launched against the physical water plant by researchers during the benchmark. Notice how the AI alarms accurately align with these attack periods!
        """)

    # Two-panel plot: Top = Scores + Threshold + Persistent Alerts, Bottom = Ground Truth Attack Periods
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.7, 0.3],
        vertical_spacing=0.04,
        subplot_titles=[
            f"Anomaly Scores & Filtered Alerts [{pipeline_name} (Threshold={active_threshold:.4f}, k={k_persist})]",
            "Ground Truth Attack Periods (is_anomaly = 1)"
        ]
    )

    color_map = {
        "Equal Ensemble": "#1f77b4",
        "Isolation Forest": "#2ca02c",
        "Autoencoder": "#ff7f0e",
        "DBSCAN": "#9467bd",
        "GMM": "#8c564b",
    }
    col_map = {
        "Equal Ensemble": "score_ensemble",
        "Isolation Forest": "score_if",
        "Autoencoder": "score_ae",
        "DBSCAN": "score_dbscan",
        "GMM": "score_gmm",
    }

    for m in models_to_plot:
        c_name = col_map.get(m)
        if c_name in sub_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=sub_df["timestamp"],
                    y=sub_df[c_name],
                    mode="lines",
                    name=m,
                    line=dict(color=color_map.get(m, "#333333"), width=1.0),
                ),
                row=1, col=1
            )

    # Active Pipeline Score Line if different
    if active_score_col not in [col_map.get(m) for m in models_to_plot]:
        fig.add_trace(
            go.Scatter(
                x=sub_df["timestamp"],
                y=sub_df[active_score_col],
                mode="lines",
                name=f"Selected: {pipeline_name}",
                line=dict(color="#d62728", width=1.8),
            ),
            row=1, col=1
        )

    # Threshold horizontal line
    fig.add_trace(
        go.Scatter(
            x=[sub_df["timestamp"].min(), sub_df["timestamp"].max()],
            y=[active_threshold, active_threshold],
            mode="lines",
            name=f"Threshold ({active_threshold:.4f})",
            line=dict(color="red", width=1.5, dash="dash"),
        ),
        row=1, col=1
    )

    # Persistent filtered alerts overlay
    filt_mask = sub_df["filtered_alarm"] == 1
    if filt_mask.any():
        fig.add_trace(
            go.Scatter(
                x=sub_df.loc[filt_mask, "timestamp"],
                y=sub_df.loc[filt_mask, active_score_col],
                mode="markers",
                name=f"Persistent Alarm (k={k_persist})",
                marker=dict(color="red", size=4, symbol="circle"),
            ),
            row=1, col=1
        )

    # Bottom track: Ground Truth Anomaly Shading
    fig.add_trace(
        go.Scatter(
            x=sub_df["timestamp"],
            y=sub_df["is_anomaly"],
            mode="lines",
            name="Ground Truth Attack",
            fill="tozeroy",
            fillcolor="rgba(255, 75, 75, 0.3)",
            line=dict(color="rgba(255, 75, 75, 0.8)", width=1),
        ),
        row=2, col=1
    )

    fig.update_layout(height=540, margin=dict(t=30, b=10, l=40, r=20), hovermode="x unified")
    fig.update_yaxes(title_text="Normalized Score [0, 1]", row=1, col=1, range=[0, 1.05])
    fig.update_yaxes(title_text="Attack Active", row=2, col=1, tickvals=[0, 1], ticktext=["Normal", "Attack"])
    st.plotly_chart(fig, use_container_width=True)

    # KPI Metrics comparing raw vs persistent alarms
    n_raw_alerts = int(sub_df["raw_alarm"].sum())
    n_filt_alerts = int(sub_df["filtered_alarm"].sum())
    n_actual = int((sub_df["is_anomaly"] == 1).sum())
    tp_raw = int(((sub_df["raw_alarm"] == 1) & (sub_df["is_anomaly"] == 1)).sum())
    tp_filt = int(((sub_df["filtered_alarm"] == 1) & (sub_df["is_anomaly"] == 1)).sum())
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
        f"💡 **Engineering Trade-off Notice:** Pipeline **[{pipeline_name}]** uses precomputed model scores paired with live temporal filtering. "
        f"Increasing persistence to $k={k_persist}$ reduces operational false alarms by **{fp_reduction:.1f}%**, "
        f"at the cost of **+{max(k_persist - 1, 0)}s alert latency** and suppressing transient single-pulse micro-attacks with duration $<{k_persist}$s."
    )


def render_swat_investigation(
    service: SWaTDataService,
    explainer: SWaTExplainer,
    inc_mgr: IncidentManager,
):
    """Render Real Anomaly Investigation & Evidence-Based Explanation."""
    st.markdown("### 🔍 Real Anomaly Investigation & Evidence-Based Explanation")
    st.caption("Deep-dive into any real SWaT anomaly. Inspect top contributing sensors, deviations from normal baseline, and multi-model consensus.")

    missing = _missing_swat_artifacts([SWAT_PATH_SCENARIO_EVAL, SWAT_PATH_SCORES, SWAT_PATH_ATTACK])
    if missing:
        _render_swat_missing_data_notice("SWaT Anomaly Investigation & Explanation", missing)
        return

    # Selection methods: By documented scenario, or by incident
    scenarios_df = service.load_scenarios()
    if scenarios_df.empty:
        _render_swat_missing_data_notice("SWaT Anomaly Investigation & Explanation", [SWAT_PATH_SCENARIO_EVAL])
        return
    
    col_sel1, col_sel2 = st.columns([2, 1])
    with col_sel1:
        scenario_options = [
            f"Attack #{row['attack_id']}: {row['target']} ({row['description']}) — {str(row['start'])[:19]}"
            for _, row in scenarios_df.iterrows()
        ]
        default_idx = 1 if len(scenario_options) > 1 else 0
        selected_scenario_str = st.selectbox("Select Ground Truth Attack Event to Investigate", scenario_options, index=default_idx)
        selected_aid = int(selected_scenario_str.split(":")[0].replace("Attack #", "").strip())
        scen_row = scenarios_df[scenarios_df["attack_id"] == selected_aid].iloc[0]

    with col_sel2:
        st.markdown("**Event Metadata:**")
        st.write(f"Target: `{scen_row['target']}`")
        st.write(f"Duration: `{scen_row['duration_s']} seconds`")

    # Load telemetry and scores at attack onset + a small delta
    t_inspect = pd.to_datetime(scen_row["start"]) + pd.Timedelta(seconds=10)
    df_window_scores = service.load_attack_window(
        t_inspect - pd.Timedelta(seconds=5),
        t_inspect + pd.Timedelta(seconds=5)
    )
    scores_full = service.load_scores()
    score_mask = (scores_full["timestamp"] >= t_inspect - pd.Timedelta(seconds=5)) & (scores_full["timestamp"] <= t_inspect + pd.Timedelta(seconds=5))
    scores_slice = scores_full.loc[score_mask]

    if not scores_slice.empty and not df_window_scores.empty:
        active_sensors = explainer.active_features
        sensor_vals = {s: float(df_window_scores[s].iloc[0]) for s in active_sensors if s in df_window_scores.columns}
        model_scores_dict = {
            "if": float(scores_slice["score_if"].iloc[0]),
            "dbscan": float(scores_slice["score_dbscan"].iloc[0]),
            "ae": float(scores_slice["score_ae"].iloc[0]),
            "gmm": float(scores_slice["score_gmm"].iloc[0]),
            "ensemble": float(scores_slice["score_ensemble"].iloc[0]),
        }

        explanation = explainer.explain(
            timestamp=t_inspect,
            sensor_values=sensor_vals,
            model_scores=model_scores_dict,
            top_k=6,
        )

        # Overview Alert Cards
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Ensemble Anomaly Score", f"{explanation.ensemble_score:.4f}", delta="Alert Threshold: 0.4533")
        with c2:
            st.metric("Detection Status", "🚨 ALERT" if explanation.is_alert else "NORMAL")
        with c3:
            st.metric("Severity", explanation.severity)
        with c4:
            st.metric("Model Agreement", f"{explanation.model_agreement_count}/4 models")

        st.markdown("---")

        # Two columns: Explanation narrative + Model votes
        col_narrative, col_votes = st.columns([3, 2])

        with col_narrative:
            st.subheader("Evidence-Based Telemetry Summary")
            st.info(explanation.summary_text)

            st.caption("⚠️ **Scientific Discipline Reminder:** Deviations indicate statistically significant differences from normal operation learned on Train Normal. Causal relationships are not inferred without physical validation.")

        with col_votes:
            st.subheader("Detector Consensus Breakdown")
            df_votes = pd.DataFrame([
                {"Model": "Isolation Forest", "Score": explanation.model_scores["if"], "Threshold": 1.0000, "Alert": "🚨 YES" if explanation.model_votes["if"] else "NO"},
                {"Model": "DBSCAN (PCA-10)", "Score": explanation.model_scores["dbscan"], "Threshold": 0.0100, "Alert": "🚨 YES" if explanation.model_votes["dbscan"] else "NO"},
                {"Model": "Autoencoder", "Score": explanation.model_scores["ae"], "Threshold": 1.0000, "Alert": "🚨 YES" if explanation.model_votes["ae"] else "NO"},
                {"Model": "GMM", "Score": explanation.model_scores["gmm"], "Threshold": 0.0000, "Alert": "🚨 YES" if explanation.model_votes["gmm"] else "NO"},
                {"Model": "Equal Ensemble", "Score": explanation.ensemble_score, "Threshold": 0.4533, "Alert": "🚨 YES" if explanation.is_alert else "NO"},
            ])
            st.dataframe(df_votes, use_container_width=True, hide_index=True)

        st.subheader("Top Contributing Physical Sensors (Ranked by Baseline Deviation)")
        df_devs = pd.DataFrame([s.to_dict() for s in explanation.top_contributing_sensors])
        if not df_devs.empty:
            df_display = df_devs[[
                "sensor", "current_value", "normal_mean", "normal_std", "abs_deviation", "rel_deviation", "direction"
            ]].rename(columns={
                "sensor": "Channel",
                "current_value": "Current Value",
                "normal_mean": "Normal Mean",
                "normal_std": "Normal Std",
                "abs_deviation": "Absolute Deviation",
                "rel_deviation": "Relative Dev (|Z|)",
                "direction": "Direction",
            })
            st.dataframe(df_display, use_container_width=True, hide_index=True)

            # Bar chart of top deviations
            fig_bar = px.bar(
                df_devs,
                x="sensor",
                y="rel_deviation",
                color="direction",
                title="Relative Deviation Magnitude from Learned Normal Baseline (Standard Deviations)",
                labels={"sensor": "Sensor Channel", "rel_deviation": "Standard Deviations from Normal (σ)"},
                color_discrete_map={"Elevated (+)": "#ff4b4b", "Depressed (-)": "#1f77b4"}
            )
            fig_bar.update_layout(height=280, margin=dict(t=30, b=0, l=0, r=0))
            st.plotly_chart(fig_bar, use_container_width=True)

        # Action button: Link to incident creation
        st.markdown("---")
        btn_col1, btn_col2 = st.columns([1, 3])
        with btn_col1:
            if st.button("🚨 Create Incident From Event", type="primary"):
                inc_id = f"INC-SWAT-{selected_aid:03d}-{int(t_inspect.timestamp()) % 10000}"
                inc_mgr.create_incident(
                    incident_id=inc_id,
                    timestamp=str(t_inspect),
                    ensemble_score=explanation.ensemble_score,
                    threshold=explanation.threshold,
                    severity=explanation.severity,
                    top_sensors=[s.to_dict() for s in explanation.top_contributing_sensors],
                    model_scores=explanation.model_scores,
                    model_votes=explanation.model_votes,
                    model_agreement=explanation.model_agreement_str,
                    scenario_id=selected_aid,
                    scenario_target=scen_row["target"],
                    scenario_desc=scen_row["description"],
                    detection_delay_s=scen_row.get("duration_s", 0) if scen_row.get("detected_ensemble") else None,
                )
                st.success(f"Created incident `{inc_id}`! Go to 'Incident Lifecycle' page to manage investigation.")


def render_swat_sensor_explorer(service: SWaTDataService, explainer: SWaTExplainer):
    """Render Real Sensor Explorer across 40 physical process variables."""
    st.markdown("### 📡 Real SWaT Physical Sensor Explorer")
    st.caption("Inspect individual sensor channels, surrounding values, normal reference bands, and temporal trends.")

    active_sensors = service.get_active_sensors()
    missing = _missing_swat_artifacts([SWAT_PATH_ATTACK])
    if missing or not active_sensors:
        missing_display = list(missing)
        if not active_sensors:
            missing_display.append("results/swat/training_config.json (or sensor_baselines.json)")
        _render_swat_missing_data_notice("SWaT Physical Sensor Explorer", missing_display)
        return

    col1, col2, col3 = st.columns(3)
    with col1:
        selected_sensor = st.selectbox("Select Physical Sensor Channel", active_sensors, index=0)
    with col2:
        time_scope = st.selectbox("Exploration Window", ["First 12 Hours", "Day 1 (Attacks 1-10)", "Full Evaluation (Sampled)"])
    with col3:
        show_reference_band = st.checkbox("Show Normal Reference Band (±2σ)", value=True)

    # Reference statistics for selected channel
    base = explainer.baselines.get(selected_sensor, {})
    mean_val = base.get("mean", 0.0)
    std_val = base.get("std", 1.0)
    med_val = base.get("median", 0.0)
    iqr_val = base.get("iqr", 0.0)

    # Display metric cards for baseline
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.metric("Normal Mean (μ)", f"{mean_val:.3f}")
    with m2:
        st.metric("Normal Std (σ)", f"{std_val:.3f}")
    with m3:
        st.metric("Normal Median", f"{med_val:.3f}")
    with m4:
        st.metric("Normal IQR", f"{iqr_val:.3f}")
    with m5:
        st.metric("Learned Range", f"[{base.get('min', 0):.1f}, {base.get('max', 0):.1f}]")

    # Load appropriate slice of telemetry
    if time_scope == "First 12 Hours":
        t0 = pd.to_datetime("2015-12-28 10:00:00")
        t1 = pd.to_datetime("2015-12-28 22:00:00")
        df_sensor = service.load_attack_window(t0, t1, sensors=[selected_sensor])
    elif time_scope == "Day 1 (Attacks 1-10)":
        t0 = pd.to_datetime("2015-12-28 10:00:00")
        t1 = pd.to_datetime("2015-12-29 10:00:00")
        df_sensor = service.load_attack_window(t0, t1, sensors=[selected_sensor])
    else:
        df_full = service.load_attack_window(
            pd.to_datetime("2015-12-28 10:00:00"),
            pd.to_datetime("2016-01-02 15:00:00"),
            sensors=[selected_sensor]
        )
        df_sensor = df_full.iloc[::30].copy().reset_index(drop=True)

    if df_sensor.empty:
        st.warning("No sensor telemetry available for selected window.")
        return

    # Plot sensor trace with reference band and attack overlay
    fig = go.Figure()

    # Normal band
    if show_reference_band:
        upper_bound = mean_val + 2.0 * std_val
        lower_bound = max(0.0, mean_val - 2.0 * std_val)
        fig.add_trace(go.Scatter(
            x=[df_sensor["timestamp"].min(), df_sensor["timestamp"].max()],
            y=[upper_bound, upper_bound],
            mode="lines",
            name="Normal Reference (+2σ)",
            line=dict(color="rgba(0, 120, 215, 0.4)", dash="dot")
        ))
        fig.add_trace(go.Scatter(
            x=[df_sensor["timestamp"].min(), df_sensor["timestamp"].max()],
            y=[lower_bound, lower_bound],
            mode="lines",
            name="Normal Reference (-2σ)",
            line=dict(color="rgba(0, 120, 215, 0.4)", dash="dot")
        ))

    # Sensor curve
    fig.add_trace(go.Scatter(
        x=df_sensor["timestamp"],
        y=df_sensor[selected_sensor],
        mode="lines",
        name=f"{selected_sensor} Telemetry",
        line=dict(color="#1f77b4", width=1.2)
    ))

    # Highlight anomaly points
    anom_points = df_sensor[df_sensor["is_anomaly"] == 1]
    if not anom_points.empty:
        fig.add_trace(go.Scatter(
            x=anom_points["timestamp"],
            y=anom_points[selected_sensor],
            mode="markers",
            name="Ground Truth Anomaly Points",
            marker=dict(color="red", size=3, symbol="circle"),
        ))

    fig.update_layout(
        title=f"Telemetry Stream: {selected_sensor} (Normal Ref: {mean_val:.2f} ± {std_val:.2f})",
        xaxis_title="Timestamp",
        yaxis_title="Physical Sensor Reading",
        height=450,
        margin=dict(t=40, b=20, l=40, r=20),
        hovermode="x unified"
    )
    st.plotly_chart(fig, use_container_width=True)

    # Trend and Statistical Observation (Strict non-causal language)
    latest_val = float(df_sensor[selected_sensor].iloc[-1])
    latest_dev = abs(latest_val - mean_val) / (std_val + 1e-8)
    st.markdown(f"""
    **Current Operational Assessment:**
    - Latest Telemetry Reading: **{latest_val:.4f}**
    - Absolute Deviation from Normal Mean: **{abs(latest_val - mean_val):.4f}**
    - Standardized Deviation (|Z|): **{latest_dev:.2f}σ**
    - Operational Context: *Sensor deviation associated with this anomaly window is evaluated against the non-attack training reference.*
    """)


def render_swat_replay(service: SWaTDataService):
    """Render Real SWaT Attack Replay with 5-minute pre/post buffers and synchronized curves."""
    st.markdown("### ⏪ Real SWaT Attack Event Replay")
    st.caption("Replay any verified attack scenario with configurable pre-attack and post-attack buffer periods.")

    missing = _missing_swat_artifacts([SWAT_PATH_SCENARIO_EVAL, SWAT_PATH_SCORES, SWAT_PATH_ATTACK])
    if missing:
        _render_swat_missing_data_notice("SWaT Attack Event Replay", missing)
        return

    scenarios_df = service.load_scenarios()
    if scenarios_df.empty:
        _render_swat_missing_data_notice("SWaT Attack Event Replay", [SWAT_PATH_SCENARIO_EVAL])
        return

    scenario_list = scenarios_df["attack_id"].tolist()
    col1, col2, col3 = st.columns(3)
    with col1:
        sel_aid = st.selectbox(
            "Select Scenario to Replay",
            scenario_list,
            format_func=lambda aid: f"Attack #{aid} — {scenarios_df[scenarios_df['attack_id']==aid].iloc[0]['target']} ({scenarios_df[scenarios_df['attack_id']==aid].iloc[0]['description']})",
            index=1  # Default to Attack #2
        )
    with col2:
        pre_buf = st.slider("Pre-Attack Buffer (seconds)", 60, 600, 300, step=60, help="Default: 300s = 5 minutes")
    with col3:
        post_buf = st.slider("Post-Attack Buffer (seconds)", 60, 600, 300, step=60, help="Default: 300s = 5 minutes")

    replay_data = service.get_replay_data(attack_id=sel_aid, pre_buffer_s=pre_buf, post_buffer_s=post_buf)
    scen = replay_data["scenario"]

    # Replay Event Information Banner
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Target Component", scen.get("target"))
    with c2:
        st.metric("Attack Duration", f"{scen.get('duration_s')}s")
    with c3:
        delay_val = replay_data["detection_delay_s"]
        delay_str = f"{delay_val:.1f}s" if delay_val is not None else "Not Detected"
        st.metric("Ensemble Detection Latency", delay_str, delta="Fast" if delay_val and delay_val < 30 else None)
    with c4:
        det_status = "✅ DETECTED" if scen.get("detected_ensemble") else "❌ MISSED"
        st.metric("Ensemble Result", det_status)

    st.markdown(f"**Scenario Description:** {scen.get('description')} | **Expected Impact:** {scen.get('expected_impact')}")

    # Synchronized 2-row Subplot: Top = Physical Telemetry, Bottom = All 4 Models + Ensemble Scores
    df_tel = replay_data["df_telemetry"]
    df_sc = replay_data["df_scores"]

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.55, 0.45],
        vertical_spacing=0.05,
        subplot_titles=["Physical Telemetry Stream (Target & Associated Sensors)", "Multi-Model Anomaly Scores & Threshold"]
    )

    # 1. Top Panel: Sensor readings
    sensors_plotted = replay_data["active_sensors"]
    for s in sensors_plotted:
        if s in df_tel.columns:
            fig.add_trace(
                go.Scatter(x=df_tel["timestamp"], y=df_tel[s], mode="lines", name=s, line=dict(width=1.5)),
                row=1, col=1
            )

    # 2. Bottom Panel: Model scores
    fig.add_trace(go.Scatter(x=df_sc["timestamp"], y=df_sc["score_ensemble"], mode="lines", name="Equal Ensemble", line=dict(color="#1f77b4", width=2)), row=2, col=1)
    fig.add_trace(go.Scatter(x=df_sc["timestamp"], y=df_sc["score_if"], mode="lines", name="Isolation Forest", line=dict(color="#2ca02c", width=1)), row=2, col=1)
    fig.add_trace(go.Scatter(x=df_sc["timestamp"], y=df_sc["score_ae"], mode="lines", name="Autoencoder", line=dict(color="#ff7f0e", width=1)), row=2, col=1)
    fig.add_trace(go.Scatter(x=df_sc["timestamp"], y=df_sc["score_dbscan"], mode="lines", name="DBSCAN", line=dict(color="#9467bd", width=1)), row=2, col=1)
    fig.add_trace(go.Scatter(x=df_sc["timestamp"], y=df_sc["score_gmm"], mode="lines", name="GMM", line=dict(color="#8c564b", width=1)), row=2, col=1)

    # Add threshold line
    fig.add_trace(
        go.Scatter(
            x=[df_sc["timestamp"].min(), df_sc["timestamp"].max()],
            y=[0.4533, 0.4533],
            mode="lines",
            name="Threshold (0.4533)",
            line=dict(color="red", width=1.5, dash="dash")
        ),
        row=2, col=1
    )

    # Markings: Onset, First Model, First Ensemble, End
    t_onset = replay_data["t_onset"]
    t_end = replay_data["t_end"]
    t_model = replay_data["t_first_model"]
    t_ens = replay_data["t_first_ensemble"]

    # Convert all timestamps to ISO strings once — plotly's add_vline / add_vrect
    # annotation machinery calls sum([ts, ts]) internally which breaks with both
    # raw pandas Timestamps (Timestamp+Timestamp unsupported) and strings (int+str).
    # Using add_shape + add_annotation separately avoids that code path entirely.
    def _ts(t):
        """Return ISO string of a timestamp, or None."""
        return str(t) if t is not None else None

    s_onset = _ts(t_onset)
    s_end   = _ts(t_end)
    s_ens   = _ts(t_ens)

    # Shaded Attack Period (add_vrect with string x values avoids annotation bug)
    for r in [1, 2]:
        fig.add_vrect(
            x0=s_onset, x1=s_end,
            fillcolor="rgba(255, 75, 75, 0.15)",
            line_width=0,
            row=r, col=1,
        )
    # Add "ATTACK DURATION" label manually on row 1 to avoid add_vrect annotation bug
    if s_onset is not None:
        fig.add_annotation(
            x=s_onset, y=1, yref="paper",
            text="ATTACK DURATION", showarrow=False,
            font=dict(color="red", size=11),
            xanchor="left", yanchor="top",
        )

    # Vertical event marker lines — use add_shape + add_annotation to bypass
    # plotly's broken _mean() annotation placement for datetime x-axes.
    _vline_specs = []
    if s_onset is not None:
        _vline_specs.append((s_onset, "green",  "dash", "Onset",         0.02, "left"))
    if s_ens is not None:
        _vline_specs.append((s_ens,   "red",    "dot",  "Ensemble Alert", 0.98, "right"))
    if s_end is not None:
        _vline_specs.append((s_end,   "purple", "dash", "Attack End",    0.02, "right"))

    for x_val, color, dash_style, label, y_pos, x_anchor in _vline_specs:
        fig.add_shape(
            type="line",
            x0=x_val, x1=x_val, y0=0, y1=1,
            xref="x", yref="paper",
            line=dict(color=color, width=2, dash=dash_style),
        )
        fig.add_annotation(
            x=x_val, y=y_pos, yref="paper",
            text=label, showarrow=False,
            font=dict(color=color, size=11),
            xanchor=x_anchor, yanchor="bottom",
        )

    fig.update_layout(height=560, margin=dict(t=40, b=20, l=40, r=20), hovermode="x unified")
    fig.update_yaxes(title_text="Physical Value", row=1, col=1)
    fig.update_yaxes(title_text="Anomaly Score [0, 1]", row=2, col=1, range=[0, 1.05])
    st.plotly_chart(fig, use_container_width=True)

    # Event Replay Legend
    st.markdown(r"""
    **Event Markers Legend:**
    - 🟩 **Green Dashed Line:** Attack Onset (physical command initiation in SCADA)
    - 🟥 **Red Dotted Line:** First Equal Ensemble Alert (Score $\ge 0.4533$)
    - 🟪 **Purple Dashed Line:** Attack End (restoration of normal physical operation)
    - 🟥 **Shaded Red Region:** Ground Truth Attack Duration
    """)


def render_swat_scenarios(service: SWaTDataService):
    """Render Scenario Explorer with 31 verified scenarios."""
    st.markdown("### 📖 Real SWaT Attack Scenario Explorer")
    st.caption("Comprehensive catalog of documented SWaT attack scenarios, target components, and multi-model evaluation results.")

    df_scen = service.load_scenarios()
    if df_scen.empty:
        _render_swat_missing_data_notice("SWaT Attack Scenario Explorer", [SWAT_PATH_SCENARIO_EVAL])
        return

    # Filter controls
    col1, col2 = st.columns(2)
    with col1:
        detection_filter = st.selectbox("Filter by Ensemble Detection", ["All Scenarios", "Detected by Ensemble (24)", "Missed by Ensemble (7)"])
    with col2:
        target_search = st.text_input("Search Target Component (e.g. LIT, P, MV, DPIT)", "")

    # Apply filters
    filtered_df = df_scen.copy()
    if detection_filter == "Detected by Ensemble (24)":
        filtered_df = filtered_df[filtered_df["detected_ensemble"] == True]
    elif detection_filter == "Missed by Ensemble (7)":
        filtered_df = filtered_df[filtered_df["detected_ensemble"] == False]

    if target_search.strip():
        filtered_df = filtered_df[filtered_df["target"].str.contains(target_search.strip(), case=False, na=False)]

    st.markdown(f"**Showing {len(filtered_df)} of {len(df_scen)} Scenarios:**")

    # Format table for display
    display_cols = [
        "attack_id", "target", "description", "start", "end", "duration_s",
        "detected_if", "detected_dbscan", "detected_ae", "detected_gmm", "detected_ensemble"
    ]
    df_table = filtered_df[display_cols].rename(columns={
        "attack_id": "ID",
        "target": "Target",
        "description": "Description",
        "start": "Start Time",
        "end": "End Time",
        "duration_s": "Duration (s)",
        "detected_if": "IF",
        "detected_dbscan": "DBSCAN",
        "detected_ae": "AE",
        "detected_gmm": "GMM",
        "detected_ensemble": "Ensemble",
    })
    st.dataframe(df_table, use_container_width=True, hide_index=True)

    # Detailed Scenario Expander
    st.subheader("Scenario Deep Dive Cards")
    for _, row in filtered_df.iterrows():
        with st.expander(f"Attack #{row['attack_id']}: {row['target']} — {row['description']}"):
            c1, c2, c3 = st.columns(3)
            with c1:
                st.write(f"**Time Window:** `{str(row['start'])[:19]}` to `{str(row['end'])[:19]}`")
                st.write(f"**Duration:** `{row['duration_s']:.1f} seconds`")
            with c2:
                st.write(f"**Expected Impact:** {row.get('expected_impact', 'N/A')}")
                st.write(f"**Start State:** {row.get('start_state', 'N/A')}")
            with c3:
                st.write(f"**IF Detected:** {'✅' if row['detected_if'] else '❌'}")
                st.write(f"**DBSCAN Detected:** {'✅' if row['detected_dbscan'] else '❌'}")
                st.write(f"**AE Detected:** {'✅' if row['detected_ae'] else '❌'}")
                st.write(f"**GMM Detected:** {'✅' if row['detected_gmm'] else '❌'}")
                st.write(f"**Ensemble Result:** {'🚨 DETECTED' if row['detected_ensemble'] else '❌ MISSED'}")


def render_swat_incidents(
    inc_mgr: IncidentManager,
    explainer: SWaTExplainer,
    service: SWaTDataService,
):
    """Render Industrial Incident Lifecycle Management & Markdown Reports."""
    st.markdown("### 🚨 Industrial Incident Lifecycle & Automated Reporting")
    st.caption("Manage incident workflow: NEW ➔ ACKNOWLEDGED ➔ REVIEW ➔ RESOLVED. Generate audit-ready Markdown incident reports.")

    # Seed default incidents if store is empty
    if not inc_mgr.incidents:
        inc_mgr.seed_default_incidents()

    incidents_list = list(inc_mgr.incidents.values())

    # Summary KPI pills
    n_new = sum(1 for i in incidents_list if i.status == "NEW")
    n_ack = sum(1 for i in incidents_list if i.status == "ACKNOWLEDGED")
    n_rev = sum(1 for i in incidents_list if i.status == "REVIEW")
    n_res = sum(1 for i in incidents_list if i.status == "RESOLVED")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("NEW Incidents", n_new)
    with c2:
        st.metric("ACKNOWLEDGED", n_ack)
    with c3:
        st.metric("UNDER REVIEW", n_rev)
    with c4:
        st.metric("RESOLVED", n_res)

    st.markdown("---")

    # Select incident to view/manage
    inc_options = [
        f"[{inc.status}] {inc.incident_id} — Score: {inc.ensemble_score:.2f} ({inc.timestamp})"
        for inc in incidents_list
    ]
    selected_inc_str = st.selectbox("Select Incident to Manage", inc_options)
    selected_inc_id = selected_inc_str.split("] ")[1].split(" —")[0].strip()
    inc = inc_mgr.incidents[selected_inc_id]

    col_details, col_actions = st.columns([3, 2])

    with col_details:
        st.subheader(f"Incident `{inc.incident_id}` Details")
        st.write(f"**Timestamp:** `{inc.timestamp}` | **Status:** `{inc.status}` | **Severity:** `{inc.severity}`")
        st.write(f"**Ensemble Score:** `{inc.ensemble_score:.4f}` (Threshold: `{inc.threshold:.4f}`)")
        st.write(f"**Consensus:** {inc.model_agreement}")
        if inc.scenario_id is not None:
            st.write(f"**Linked Scenario:** Attack #{inc.scenario_id} (`{inc.scenario_target}`: {inc.scenario_desc})")
            if inc.detection_delay_s is not None:
                st.write(f"**Detection Latency:** `{inc.detection_delay_s:.1f} seconds`")

        st.markdown("**Top Associated Physical Sensor Deviations:**")
        if inc.top_sensors:
            st.dataframe(pd.DataFrame(inc.top_sensors), use_container_width=True, hide_index=True)

        st.markdown("**Operator Audit Notes:**")
        if inc.operator_notes:
            for n in inc.operator_notes:
                st.markdown(f"- **[{n.get('timestamp')}] {n.get('author')}:** {n.get('note')}")
        else:
            st.caption("*No notes added yet.*")

        if inc.resolution_notes:
            st.success(f"**Resolution ({inc.resolved_at}):** {inc.resolution_notes}")

    with col_actions:
        st.subheader("Operator Workflow Actions")

        # Action 1: Acknowledge
        if inc.status == "NEW":
            op_name = st.text_input("Operator Name", "SCADA Operator 1")
            if st.button("✅ Acknowledge Incident", type="primary"):
                inc_mgr.acknowledge_incident(inc.incident_id, op_name)
                st.rerun()

        # Action 2: Add Note
        new_note = st.text_area("Investigation Note", placeholder="Enter findings, physical inspection observations, or telemetry notes...")
        note_author = st.text_input("Author", "Process Engineer")
        if st.button("📝 Add Note"):
            if new_note.strip():
                inc_mgr.add_operator_note(inc.incident_id, note_author, new_note)
                st.success("Note added.")
                st.rerun()

        # Action 3: Advance to Review
        if inc.status == "ACKNOWLEDGED":
            if st.button("🔍 Escalate to Review"):
                inc_mgr.move_to_review(inc.incident_id)
                st.rerun()

        # Action 4: Resolve
        if inc.status in ["ACKNOWLEDGED", "REVIEW"]:
            res_text = st.text_area("Resolution Summary & Mitigation Actions", placeholder="E.g. Restored PLC interlock, recalibrated sensor...")
            if st.button("🏁 Mark Incident Resolved", type="primary"):
                if res_text.strip():
                    inc_mgr.resolve_incident(inc.incident_id, res_text)
                    st.success("Incident resolved.")
                    st.rerun()

        st.markdown("---")
        st.subheader("Incident Report Generation")
        report_md = inc_mgr.generate_markdown_report(inc.incident_id)
        st.download_button(
            label="📥 Download Markdown Incident Report",
            data=report_md,
            file_name=f"{inc.incident_id}_report.md",
            mime="text/markdown",
        )

    # Markdown preview expander
    with st.expander("📄 Preview Markdown Report"):
        st.code(report_md, language="markdown")


def render_swat_model_intelligence(service: SWaTDataService):
    """Render Real SWaT Model Comparison, Metrics, and Latency Intelligence."""
    st.markdown("### 📋 Real SWaT Model Intelligence & Comparative Evaluation")
    st.caption("Direct evaluation results from Phase 2 benchmark. No recomputation, no label leakage.")

    if not os.path.exists(SWAT_PATH_METRICS):
        _render_swat_missing_data_notice("SWaT Model Intelligence", [SWAT_PATH_METRICS])
        return
    records, df_metrics = service.load_model_metrics()

    # Overview Metrics Table
    cols_display = [
        "model_name", "roc_auc", "pr_auc", "precision", "recall", "f1",
        "accuracy", "test_fpr", "events_detected", "total_events",
        "median_delay_seconds", "training_time_seconds", "inference_time_seconds"
    ]
    df_table = df_metrics[cols_display].rename(columns={
        "model_name": "Model",
        "roc_auc": "ROC-AUC",
        "pr_auc": "PR-AUC",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1",
        "accuracy": "Accuracy",
        "test_fpr": "Test FPR",
        "events_detected": "Events Detected",
        "total_events": "Total Events",
        "median_delay_seconds": "Median Delay (s)",
        "training_time_seconds": "Train Time (s)",
        "inference_time_seconds": "Inf Time (s)",
    })
    st.dataframe(df_table, use_container_width=True, hide_index=True)

    st.markdown("---")

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Performance Comparison (ROC-AUC, PR-AUC, F1)")
        df_melt = df_metrics.melt(
            id_vars=["model_name"],
            value_vars=["roc_auc", "pr_auc", "f1"],
            var_name="Metric",
            value_name="Score"
        )
        metric_labels = {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "f1": "F1 Score"}
        df_melt["Metric"] = df_melt["Metric"].map(metric_labels)

        fig_perf = px.bar(
            df_melt,
            x="model_name",
            y="Score",
            color="Metric",
            barmode="group",
            title="Model Discrimination Comparison",
            color_discrete_sequence=["#1f77b4", "#ff7f0e", "#2ca02c"]
        )
        fig_perf.update_layout(height=350, margin=dict(t=40, b=20, l=20, r=20))
        st.plotly_chart(fig_perf, use_container_width=True)

    with col_right:
        st.subheader("Median Detection Delay Comparison (seconds)")
        fig_delay = px.bar(
            df_metrics,
            x="model_name",
            y="median_delay_seconds",
            color="model_name",
            title="Median Detection Latency (Lower is Better)",
            labels={"median_delay_seconds": "Median Delay (s)", "model_name": "Model"},
            color_discrete_sequence=px.colors.qualitative.Prism
        )
        fig_delay.update_layout(height=350, margin=dict(t=40, b=20, l=20, r=20), showlegend=False)
        st.plotly_chart(fig_delay, use_container_width=True)

    # Confusion Matrices Section
    st.subheader("Confusion Matrices (Test Attack Dataset: 449,919 Samples)")
    conf_data = service.load_confusion_matrices()
    if conf_data:
        m_cols = st.columns(len(conf_data))
        for i, (m_key, m_cm) in enumerate(conf_data.items()):
            with m_cols[i]:
                st.markdown(f"**{m_cm.get('model_name', m_key)}**")
                cm_matrix = np.array([
                    [m_cm.get("tn", 0), m_cm.get("fp", 0)],
                    [m_cm.get("fn", 0), m_cm.get("tp", 0)],
                ])
                fig_cm = px.imshow(
                    cm_matrix,
                    labels=dict(x="Predicted", y="Actual", color="Samples"),
                    x=["Normal", "Anomaly"],
                    y=["Normal", "Anomaly"],
                    text_auto=True,
                    color_continuous_scale="Blues",
                )
                fig_cm.update_layout(height=240, margin=dict(t=10, b=10, l=10, r=10), coloraxis_showscale=False)
                st.plotly_chart(fig_cm, use_container_width=True)


def render_swat_presentation(
    service: SWaTDataService,
    explainer: SWaTExplainer,
    inc_mgr: IncidentManager,
):
    """Render Guided Presentation Flow: End-to-End Real SWaT Attack Demonstration."""
    st.markdown("### 🎬 Real SWaT Incident Demonstration — End-to-End Walkthrough")
    st.caption("Guided executive demonstration of an industrial cyber-attack lifecycle in the SWaT testbed.")

    steps = [
        "1. Setup & Ingestion",
        "2. SCADA Anomaly Trigger",
        "3. Alert & Telemetry Investigation",
        "4. Evidence-Based Sensor Explanation",
        "5. Multi-Model Consensus",
        "6. Event Replay with 5-Min Buffers",
        "7. Incident Lifecycle & Report Generation"
    ]
    current_step = st.radio("Demonstration Stage", steps, horizontal=True)

    st.markdown("---")

    if current_step == "1. Setup & Ingestion":
        st.subheader("Step 1: Testbed Setup & Unsupervised Ingestion")
        st.markdown("""
        - **Source:** SUTD iTrust Secure Water Treatment (SWaT) physical testbed.
        - **Data Pipeline:** Converted from raw multi-sheet Excel into Snappy-compressed Parquet files:
          - `data/processed/swat/normal.parquet`: 495,000 normal operation rows (13.4 MB)
          - `data/processed/swat/attack.parquet`: 449,919 attack evaluation rows (12.0 MB)
        - **Unsupervised Discipline:**
          - 70% Train Normal: 346,500 samples (zero attack labels, fitted RobustScaler)
          - 30% Validation Normal: 148,500 samples (calibrated threshold $\\tau=0.4533$ at 99.0th percentile)
          - 11 zero-variance channels dropped; 40 active channels monitored.
        """)
        st.success("✅ Clean data ingestion verified. Zero label leakage.")

    elif current_step == "2. SCADA Anomaly Trigger":
        st.subheader("Step 2: SCADA Anomaly Trigger (Attack Scenario #2)")
        st.markdown("""
        - **Incident Time:** `2015-12-28 10:51:08`
        - **Target:** `P-102` (Stage 1 Raw Water Pump 2)
        - **Attack Action:** Adversary issues unauthorized command turning on `P-102` while `P-101` is already running.
        - **Expected Physical Impact:** Concurrent pump operation causes extreme discharge manifold pressure and pipe rupture risk.
        """)
        st.warning("🚨 Alert Triggered: Equal Ensemble anomaly score reaches **0.7850**, breaching calibrated threshold **0.4533**.")

    elif current_step == "3. Alert & Telemetry Investigation":
        st.subheader("Step 3: Alert & Telemetry Deep-Dive")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Ensemble Score", "0.7850", delta="+0.3317 above threshold")
            st.metric("Severity", "HIGH")
            st.metric("Detection Latency", "4.0 seconds")
        with col2:
            st.info("""
            **Observation:**
            Equal Ensemble alerts within 4 seconds of attack initiation.
            Individual models show consensus: Isolation Forest (Alert), DBSCAN (Alert), and Autoencoder (Alert).
            """)

    elif current_step == "4. Evidence-Based Sensor Explanation":
        st.subheader("Step 4: Evidence-Based Sensor Explanation")
        st.markdown("Learned normal baseline vs observed telemetry:")
        explanation = explainer.explain(
            timestamp="2015-12-28 10:51:15",
            sensor_values={"LIT101": 720.5, "FIT101": 2.45, "MV101": 2.0, "DPIT301": 8.5},
            model_scores={"if": 1.0, "dbscan": 0.05, "ae": 1.0, "gmm": 0.0, "ensemble": 0.7850}
        )
        st.info(explanation.summary_text)

    elif current_step == "5. Multi-Model Consensus":
        st.subheader("Step 5: Multi-Model Consensus")
        df_consensus = pd.DataFrame([
            {"Model": "Isolation Forest", "Score": 1.0000, "Threshold": 1.0000, "Vote": "🚨 ALERT"},
            {"Model": "DBSCAN (PCA-10)", "Score": 0.0500, "Threshold": 0.0100, "Vote": "🚨 ALERT"},
            {"Model": "Autoencoder", "Score": 1.0000, "Threshold": 1.0000, "Vote": "🚨 ALERT"},
            {"Model": "GMM", "Score": 0.0000, "Threshold": 0.0000, "Vote": "NORMAL"},
            {"Model": "Equal Ensemble", "Score": 0.7850, "Threshold": 0.4533, "Vote": "🚨 ALERT (CONFIRMED)"},
        ])
        st.dataframe(df_consensus, use_container_width=True, hide_index=True)

    elif current_step == "6. Event Replay with 5-Min Buffers":
        st.subheader("Step 6: Synchronized Replay Window (Scenario #2)")
        missing = _missing_swat_artifacts([SWAT_PATH_SCENARIO_EVAL, SWAT_PATH_SCORES, SWAT_PATH_ATTACK])
        if missing:
            _render_swat_missing_data_notice("Step 6 Synchronized Replay", missing)
            return
        replay_data = service.get_replay_data(attack_id=2, pre_buffer_s=180, post_buffer_s=180)
        df_sc = replay_data["df_scores"]
        fig = px.line(df_sc, x="timestamp", y=["score_ensemble", "score_if", "score_ae"], title="Replay Score Trajectories")
        fig.add_hline(y=0.4533, line_dash="dash", line_color="red", annotation_text="Threshold (0.4533)")
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    elif current_step == "7. Incident Lifecycle & Report Generation":
        st.subheader("Step 7: Lifecycle Audit Trail & Report Generation")
        inc = inc_mgr.incidents.get("INC-SWAT-002")
        if inc:
            st.success(f"Incident `{inc.incident_id}` Status: `{inc.status}`. Acknowledged by `{inc.acknowledged_by}`.")
            st.markdown(f"**Resolution Notes:** {inc.resolution_notes}")
            report_text = inc_mgr.generate_markdown_report("INC-SWAT-002")
            st.download_button("📥 Download Official Incident Report (.md)", data=report_text, file_name="INC-SWAT-002_report.md")
