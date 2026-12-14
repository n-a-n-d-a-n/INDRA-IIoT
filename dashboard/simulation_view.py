"""Interactive Industrial Process Simulation & Live Anomaly Detection Console (Phase 8D).

Provides a fully interactive, stateful digital twin simulation environment with:
1. Simulation Clock & Execution Controls: Start, Pause, Single-Step, Reset, dt control.
2. Operator Control Panel: Direct actuation of pumps (on/off, speed) and valves (0-100%).
3. Fault Injection Console: Injection and removal of physical faults (pump trip, valve stuck, leak)
   and observation-layer cyber attacks (sensor stuck, bias, drift, flow-meter spoofing).
4. Synchronized SCADA Strip Charts:
   - Physical Telemetry: Tank levels, pump discharge flows, valve positions.
   - Live Anomaly Scores: Multi-model ensemble, Isolation Forest, Autoencoder, GMM with thresholds.
   - Cyber-Physical Comparison: True physical state vs. corrupted telemetry observation.
5. Real-Time Alarm & Explainability Banner:
   - Immediate detection alert with detector agreement votes.
   - ProcessConsistencyMonitor invariant violations (e.g., pump running with zero flow).
   - Top contributing sensor deviations.
"""
from __future__ import annotations

import collections
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.simulation.faults import FaultInjector, FaultType, FaultCategory
from src.simulation.live_simulator import LiveIndustrialSimulator
from src.simulation.online_detector import OnlineAnomalyDetector, OnlineDetectionResult


def init_simulation_state():
    """Initialize persistent simulation components in Streamlit session state."""
    if "live_sim" not in st.session_state:
        st.session_state.live_sim = LiveIndustrialSimulator(n_trains=2, seed=42, enable_noise=True)

    if "fault_injector" not in st.session_state:
        st.session_state.fault_injector = FaultInjector()

    if "online_detector" not in st.session_state:
        det = OnlineAnomalyDetector(history_buffer_size=100, random_state=42)
        det.fit_baseline(n_baseline_samples=250)
        st.session_state.online_detector = det

    if "telemetry_history" not in st.session_state:
        st.session_state.telemetry_history = collections.deque(maxlen=120)

    if "detection_history" not in st.session_state:
        st.session_state.detection_history = collections.deque(maxlen=120)

    if "sim_is_running" not in st.session_state:
        st.session_state.sim_is_running = False

    if "latest_detection_result" not in st.session_state:
        st.session_state.latest_detection_result = None


def step_simulation(dt: float = 1.0):
    """Execute one simulation cycle with fault application, physics, and live scoring."""
    sim: LiveIndustrialSimulator = st.session_state.live_sim
    injector: FaultInjector = st.session_state.fault_injector
    detector: OnlineAnomalyDetector = st.session_state.online_detector

    # 1. Apply active physical faults into simulator state
    injector.apply_physical_faults(sim)

    # 2. Advance physical simulation equations by dt
    raw_telemetry = sim.step(dt=dt)

    # 3. Apply active observation-layer faults to corrupt sensor readings
    observed_telemetry = injector.corrupt_telemetry(raw_telemetry, sim.current_time_s)

    # 4. Perform real-time anomaly detection inference
    det_result: OnlineDetectionResult = detector.score_observation(
        observed_telemetry,
        sim_time=sim.current_time_s
    )

    # 5. Record histories for rolling strip charts
    telemetry_record = dict(observed_telemetry)
    telemetry_record["sim_time"] = sim.current_time_s
    telemetry_record["step_count"] = sim.step_count
    # Record ground truth for Train 1 physical comparison
    tr1 = sim.trains[0]
    telemetry_record["_true_flow_1"] = tr1.flow_1
    telemetry_record["_true_tank_level"] = tr1.tank_level
    telemetry_record["_true_pump_speed"] = tr1.pump_speed

    st.session_state.telemetry_history.append(telemetry_record)

    score_record = {
        "sim_time": sim.current_time_s,
        "score_ensemble": det_result.norm_scores.get("ensemble", 0.0),
        "score_if": det_result.norm_scores.get("isolation_forest", 0.0),
        "score_ae": det_result.norm_scores.get("autoencoder", 0.0),
        "score_gmm": det_result.norm_scores.get("gmm", 0.0),
        "th_ensemble": det_result.thresholds.get("ensemble", 0.5),
        "overall_alert": det_result.overall_alert,
        "has_violation": len(det_result.consistency_violations) > 0,
    }
    st.session_state.detection_history.append(score_record)
    st.session_state.latest_detection_result = det_result


def render_simulation_page():
    """Main rendering entrypoint for the Interactive Simulation console."""
    init_simulation_state()

    sim: LiveIndustrialSimulator = st.session_state.live_sim
    injector: FaultInjector = st.session_state.fault_injector
    detector: OnlineAnomalyDetector = st.session_state.online_detector
    tr1 = sim.trains[0]

    # Header and Architecture Badge
    st.markdown("### 🎮 Interactive Industrial Process Simulation & Online Detection")
    st.caption("Stateful hydraulic digital twin with operator actuation, fault injection, and live multi-model inference.")

    # Distinct visible mode badge
    st.markdown("""
    <div style="background-color:#1e3d59; color:white; padding:0.6rem 1.2rem; border-radius:0.4rem; font-weight:bold; margin-bottom:1rem; display:flex; align-items:center; justify-content:space-between;">
        <span>🏭 DIGITAL TWIN SIMULATION ENGINE: ACTIVE (MASS-BALANCE DIFFERENTIAL SOLVER)</span>
        <span style="font-size:0.85rem; font-weight:normal; background:rgba(255,255,255,0.2); padding:0.2rem 0.5rem; border-radius:3px;">IN-PROCESS PYTHON SOLVER</span>
    </div>
    """, unsafe_allow_html=True)

    # Friendly Newcomer Quick-Start Guide
    with st.expander("🚀 Quick-Start Guide: How to use this simulation in 3 easy steps", expanded=True):
        col_q1, col_q2, col_q3 = st.columns(3)
        with col_q1:
            st.markdown("""
            **1️⃣ Advance the Clock**
            Click **`▶️ Step (1s)`** or **`▶️ Run 10s`** below.
            Watch the water tank level, pump discharge flow, and line pressure change in real time.
            """)
        with col_q2:
            st.markdown("""
            **2️⃣ Adjust Physical Controls**
            Slide **`Pump 101 Speed`** or click **`🔴 Turn Pump OFF`**.
            Observe how the water output drops and the tank fills or drains physically according to real fluid mass balance!
            """)
        with col_q3:
            st.markdown("""
            **3️⃣ Inject Cyber Attack & Watch AI Detect It**
            Choose an attack (like **`Fake Flow Sensor`**) and click **`⚠️ Inject Selected Fault`**.
            The alert banner immediately flashes **RED** and explains what went wrong!
            """)

    # Friendly Plain-English Glossary
    with st.expander("📖 Plain-English Glossary: What do these industrial codes mean?", expanded=False):
        st.markdown("""
| Code / Term | Plain-English Meaning | Normal Baseline | What it Measures / Does |
| :--- | :--- | :--- | :--- |
| **💧 LIT_101** | **Water Tank Level** | ~55% (40% - 70%) | **L**evel **I**ndicating **T**ransmitter: Measures how full Water Tank 1 is. |
| **🌊 FIT_101** | **Pump Water Flow** | ~24.5 m³/h | **F**low **I**ndicating **T**ransmitter: Measures water flowing out of Pump 101. |
| **🚰 FIT_102** | **Output Delivery Flow** | ~24.5 m³/h | Measures water exiting through the downstream motorized valve into the treatment line. |
| **⚡ PIT_101** | **Pipe Pressure** | ~3.1 bar | **P**ressure **I**ndicating **T**ransmitter: Measures water pressure in the pipe. |
| **🎛️ MV_101** | **Motorized Control Valve** | 75% Open | Electric valve you can open or close to throttle downstream water delivery. |
| **🧠 AI Anomaly Score** | **Suspicion Level (0.0 to 1.0)** | < 0.50 | 0.0 means normal healthy operation; 1.0 means an extreme physical failure or cyber attack. |
| **🛑 Alarm Threshold** | **Danger Cutoff Line** | ~0.50 (Red Dash) | Calibrated cutoff. When the AI score crosses above this line, a red alarm is sounded. |
        """)

    # -------------------------------------------------------------------------
    # 1. Master Control Ribbon (Clock, Step, Reset, Status)
    # -------------------------------------------------------------------------
    col_clk1, col_clk2, col_clk3, col_clk4, col_clk5, col_clk6 = st.columns([1.5, 1, 1, 1, 1, 1.5])

    with col_clk1:
        st.metric("Simulation Clock", f"{sim.current_time_s:.1f} s", delta=f"Step #{sim.step_count}")

    with col_clk2:
        if st.button("▶️ Step (1s)", use_container_width=True, help="Advance simulation by 1 second"):
            step_simulation(dt=1.0)
            st.rerun()

    with col_clk3:
        if st.button("⏩ Step (5s)", use_container_width=True, help="Advance simulation by 5 seconds"):
            for _ in range(5):
                step_simulation(dt=1.0)
            st.rerun()

    with col_clk4:
        run_label = "⏸️ Pause" if st.session_state.sim_is_running else "▶️ Run 10s"
        if st.button(run_label, use_container_width=True):
            if not st.session_state.sim_is_running:
                for _ in range(10):
                    step_simulation(dt=1.0)
                st.rerun()

    with col_clk5:
        if st.button("🔄 Reset Sim", use_container_width=True, help="Reset simulation state to fresh baseline"):
            sim.reset(seed=42)
            injector.clear_all_faults(sim)
            st.session_state.telemetry_history.clear()
            st.session_state.detection_history.clear()
            st.session_state.latest_detection_result = None
            st.success("Simulation reset to initial conditions.")
            st.rerun()

    with col_clk6:
        n_faults = len(injector.active_faults)
        fault_badge = "🔴 FAULT ACTIVE" if n_faults > 0 else "🟢 NOMINAL"
        st.metric("Process Health", fault_badge, delta=f"{n_faults} active faults" if n_faults else "Nominal", delta_color="inverse" if n_faults else "normal")

    st.markdown("---")

    # -------------------------------------------------------------------------
    # 2. Live Alarm & Diagnostic Banner
    # -------------------------------------------------------------------------
    res: Optional[OnlineDetectionResult] = st.session_state.latest_detection_result
    if res is not None:
        if res.overall_alert:
            st.markdown(f"""
            <div style="background-color:#b71c1c; color:white; padding:1rem; border-radius:0.5rem; margin-bottom:1rem; border-left:6px solid #ff5252;">
                <div style="font-size:1.2rem; font-weight:bold; display:flex; align-items:center; justify-content:space-between;">
                    <span>🚨 CRITICAL INDUSTRIAL ANOMALY ALARM ACTIVE</span>
                    <span style="font-size:0.9rem; background:rgba(0,0,0,0.3); padding:0.2rem 0.6rem; border-radius:4px;">T = {res.sim_time:.1f}s</span>
                </div>
                <div style="margin-top:0.5rem; font-size:0.95rem;">
                    <strong>Triggered Rules & Detections:</strong>
                    <ul>
                        {''.join(f'<li>{r}</li>' for r in res.alert_reasons)}
                    </ul>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="background-color:#1b5e20; color:white; padding:0.8rem 1rem; border-radius:0.5rem; margin-bottom:1rem; border-left:6px solid #4caf50; display:flex; align-items:center; justify-content:space-between;">
                <div>
                    <strong>✅ PROCESS OPERATING WITHIN NORMAL ENVELOPE</strong>
                    <div style="font-size:0.85rem; opacity:0.9;">All multi-model anomaly scores below calibrated thresholds. Process consistency invariants verified.</div>
                </div>
                <div style="font-size:0.85rem; background:rgba(0,0,0,0.25); padding:0.2rem 0.6rem; border-radius:4px;">
                    Ensemble Score: {res.norm_scores.get('ensemble', 0.0):.3f} / Threshold {res.thresholds.get('ensemble', 0.5):.3f}
                </div>
            </div>
            """, unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # 3. Two-Column Dashboard Layout: Operator Controls vs. Fault Injection
    # -------------------------------------------------------------------------
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("🕹️ Operator Actuator Controls (Train 1)")
        st.caption("Operate pumps and valves to observe real-time hydraulic mass balance.")

        c_p1, c_p2 = st.columns(2)
        with c_p1:
            p1_state_label = "Pump 101 Power: ON" if tr1.pump_state == 1 else "Pump 101 Power: OFF"
            p1_btn_label = "🔴 Turn Pump OFF" if tr1.pump_state == 1 else "🟢 Turn Pump ON"
            st.write(f"**Status:** `{p1_state_label}`")
            if st.button(p1_btn_label, use_container_width=True):
                sim.toggle_pump(train_idx=0)
                step_simulation(dt=1.0)
                st.rerun()

        with c_p2:
            st.write(f"**Mechanical Speed:** `{tr1.pump_speed:.2f}` (Setpoint: `{tr1.pump_target_speed:.2f}`)")
            new_speed = st.slider(
                "Pump 101 Speed Setpoint",
                min_value=0.0,
                max_value=1.0,
                value=float(tr1.pump_target_speed),
                step=0.05,
                key="pump_speed_slider",
                help="Command pump speed. Speed transitions follow a physical acceleration time constant."
            )
            if abs(new_speed - tr1.pump_target_speed) > 0.01:
                sim.set_pump_speed(new_speed, train_idx=0)
                step_simulation(dt=1.0)
                st.rerun()

        st.markdown("**Control Valve MV 101:**")
        new_valve = st.slider(
            "Valve 101 Opening Position [%]",
            min_value=0.0,
            max_value=100.0,
            value=float(tr1.valve_target_pos),
            step=5.0,
            key="valve_pos_slider",
            help="Modulate downstream flow. Closing throttles FIT_102 and increases line pressure."
        )
        if abs(new_valve - tr1.valve_target_pos) > 0.5:
            sim.set_valve_position(new_valve, train_idx=0)
            step_simulation(dt=1.0)
            st.rerun()

        # Telemetry Gauge Cards
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("💧 Tank Level (LIT_101)", f"{tr1.tank_level:.1f} %", delta="Normal: ~55%" if abs(tr1.tank_level - 55) < 10 else "Draining/Filling")
        m2.metric("🌊 Pump Flow (FIT_101)", f"{tr1.flow_1:.1f} m³/h", delta="Running" if tr1.pump_state == 1 and tr1.flow_1 > 5 else "Pump Off")
        m3.metric("🚰 Output Flow (FIT_102)", f"{tr1.flow_2:.1f} m³/h")
        m4.metric("⚡ Pressure (PIT_101)", f"{tr1.pressure_1:.2f} bar")

    with col_right:
        st.subheader("⚡ Fault & Cyber Attack Injection Console")
        st.caption("Inject physical mechanical failures or sensor observation corruptions.")

        f_col1, f_col2 = st.columns(2)
        with f_col1:
            selected_fault_type = st.selectbox(
                "Select Fault Scenario",
                [
                    "🚨 Fake Flow Sensor (WaDi Attack #2) — Pump is OFF, sensor falsely reports flow",
                    "⚙️ Pump Trip / Mechanical Jam — Pump hardware suddenly halts",
                    "🔒 Valve Stuck Closed — Valve freezes at 0%, choking flow",
                    "💥 Pipe Leak / Rupture — Physical leak causing fluid loss",
                    "❄️ Sensor Frozen / Stuck — Reading holds last value and freezes",
                    "📈 Sensor Tampering / Bias — Hacker offsets reading by +15 units",
                    "📉 Sensor Calibration Drift — Gradual sensor error drift over time",
                    "⚡ Sensor Voltage Spike — Sudden sharp spike in readings",
                ],
                index=0,
                help="Choose a simulated cyber attack or physical equipment fault to inject into the live system."
            )

        with f_col2:
            target_sensor_choice = st.selectbox(
                "Target Sensor Channel",
                [
                    "FIT_101 (Pump Flow Rate Sensor)",
                    "LIT_101 (Water Tank Level Sensor)",
                    "PIT_101 (Pipe Pressure Sensor)",
                    "MV_101 (Motorized Valve Feedback)",
                    "FIT_102 (Downstream Output Flow)",
                ],
                index=0,
                help="Select which sensor channel to tamper with."
            )
            target_sensor = target_sensor_choice.split()[0]

        btn_inj1, btn_inj2 = st.columns(2)
        with btn_inj1:
            if st.button("⚠️ Inject Selected Fault", use_container_width=True):
                ft_enum = FaultType.FLOW_METER_SPOOFING
                params = {}

                if "Pump Trip" in selected_fault_type or "PUMP_TRIP" in selected_fault_type:
                    ft_enum = FaultType.PUMP_TRIP
                    target_sensor = "train_1"
                elif "Valve Stuck" in selected_fault_type or "VALVE_STUCK" in selected_fault_type:
                    ft_enum = FaultType.VALVE_STUCK
                    params = {"stuck_position": 0.0}
                    target_sensor = "train_1"
                elif "Pipe Leak" in selected_fault_type or "PIPE_LEAK" in selected_fault_type:
                    ft_enum = FaultType.PIPE_LEAK
                    params = {"leak_rate": 15.0}
                    target_sensor = "train_1"
                elif "Frozen" in selected_fault_type or "SENSOR_STUCK" in selected_fault_type:
                    ft_enum = FaultType.SENSOR_STUCK
                    params = {"value": 55.0}
                elif "Bias" in selected_fault_type or "SENSOR_BIAS" in selected_fault_type:
                    ft_enum = FaultType.SENSOR_BIAS
                    params = {"bias": 15.0}
                elif "Drift" in selected_fault_type or "SENSOR_DRIFT" in selected_fault_type:
                    ft_enum = FaultType.SENSOR_DRIFT
                    params = {"drift_rate": 0.5}
                elif "Spike" in selected_fault_type or "SENSOR_SPIKE" in selected_fault_type:
                    ft_enum = FaultType.SENSOR_SPIKE
                    params = {"magnitude": 35.0}
                elif "Fake Flow" in selected_fault_type or "FLOW_METER_SPOOFING" in selected_fault_type:
                    ft_enum = FaultType.FLOW_METER_SPOOFING
                    target_sensor = "FIT_101"
                    params = {"spoofed_flow": 24.5}
                    target_sensor = "FIT_101"
                    params = {"spoofed_flow": 24.5}

                fid = injector.inject_fault(
                    fault_type=ft_enum,
                    target=target_sensor,
                    params=params,
                    current_sim_time=sim.current_time_s
                )
                step_simulation(dt=1.0)
                st.success(f"Fault injected: {fid}")
                st.rerun()

        with btn_inj2:
            if st.button("🧹 Clear All Active Faults", use_container_width=True):
                injector.clear_all_faults(sim, current_sim_time=sim.current_time_s)
                step_simulation(dt=1.0)
                st.info("All active faults removed. Physical settings restored.")
                st.rerun()

        # Active Faults List
        active_list = injector.get_active_fault_list()
        if active_list:
            st.markdown("**Currently Active Faults:**")
            for af in active_list:
                st.error(f"• **{af['fault_id']}**: {af['fault_type']} on `{af['target']}` ({af['category']})")
        else:
            st.info("No active faults currently injected.")

    st.markdown("---")

    # -------------------------------------------------------------------------
    # 4. Synchronized Multi-Panel Strip Charts
    # -------------------------------------------------------------------------
    st.subheader("📈 Live Synchronized Telemetry & Anomaly Intelligence")

    with st.expander("💡 How to Read these 3 Real-Time Charts", expanded=False):
        st.markdown("""
        - **Chart 1 (Physical Sensor Telemetry):** Shows the real-time sensor measurements over time (Water level in blue, Pump flow in green, Downstream flow in cyan, Pressure in purple).
        - **Chart 2 (AI Anomaly Scores):** Shows what the machine learning models (Isolation Forest, Autoencoder, GMM, Ensemble) think right now. The **Red Dashed Line** is the alarm limit. If the solid red line climbs above the dashed line, an alarm triggers!
        - **Chart 3 (Cyber Attack Proof):** Shows the difference between **What the sensor is reporting** (red line) and **What is actually happening physically in reality** (dashed green line). During a spoofing attack, you will clearly see them split apart!
        """)

    if len(st.session_state.telemetry_history) > 1:
        df_tel = pd.DataFrame(st.session_state.telemetry_history)
        df_sc = pd.DataFrame(st.session_state.detection_history)

        fig = make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            row_heights=[0.38, 0.38, 0.24],
            vertical_spacing=0.06,
            subplot_titles=[
                "1. Physical Process Sensors (Tank Level, Pump Flow, Output Flow & Pressure)",
                "2. Real-Time AI Anomaly Scores vs. Red Alarm Threshold Line",
                "3. Cyber Attack Proof: Reported Sensor Telemetry vs. True Physical Reality"
            ]
        )

        # Panel 1: Physical Telemetry
        fig.add_trace(go.Scatter(x=df_tel["sim_time"], y=df_tel["LIT_101"], mode="lines", name="💧 Tank Level (LIT_101) [%]", line=dict(color="#1f77b4", width=2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=df_tel["sim_time"], y=df_tel["FIT_101"], mode="lines", name="🌊 Pump Flow (FIT_101) [m³/h]", line=dict(color="#2ca02c", width=2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=df_tel["sim_time"], y=df_tel["FIT_102"], mode="lines", name="🚰 Output Flow (FIT_102) [m³/h]", line=dict(color="#17becf", width=1.5)), row=1, col=1)
        fig.add_trace(go.Scatter(x=df_tel["sim_time"], y=df_tel["PIT_101"], mode="lines", name="⚡ Pressure (PIT_101) [bar]", line=dict(color="#9467bd", width=1.5)), row=1, col=1)

        # Panel 2: Model Scores & Threshold
        fig.add_trace(go.Scatter(x=df_sc["sim_time"], y=df_sc["score_ensemble"], mode="lines", name="🚨 AI Ensemble Score", line=dict(color="#d62728", width=2.5)), row=2, col=1)
        fig.add_trace(go.Scatter(x=df_sc["sim_time"], y=df_sc["score_ae"], mode="lines", name="Autoencoder Score", line=dict(color="#ff7f0e", width=1.2, dash="dot")), row=2, col=1)
        fig.add_trace(go.Scatter(x=df_sc["sim_time"], y=df_sc["score_if"], mode="lines", name="Isolation Forest Score", line=dict(color="#2ca02c", width=1.2, dash="dot")), row=2, col=1)
        fig.add_trace(go.Scatter(x=df_sc["sim_time"], y=df_sc["score_gmm"], mode="lines", name="GMM Score", line=dict(color="#8c564b", width=1.2, dash="dot")), row=2, col=1)

        # Add Threshold Line
        if "th_ensemble" in df_sc.columns:
            th_val = df_sc["th_ensemble"].iloc[-1]
            fig.add_trace(
                go.Scatter(
                    x=[df_sc["sim_time"].min(), df_sc["sim_time"].max()],
                    y=[th_val, th_val],
                    mode="lines",
                    name=f"🛑 Alarm Threshold Limit ({th_val:.3f})",
                    line=dict(color="red", width=1.5, dash="dash")
                ),
                row=2, col=1
            )

        # Panel 3: Ground Truth vs. Sensor Spoofing
        fig.add_trace(go.Scatter(x=df_tel["sim_time"], y=df_tel["FIT_101"], mode="lines", name="⚠️ Sensor Reading (What the screen sees)", line=dict(color="#d62728", width=2)), row=3, col=1)
        fig.add_trace(go.Scatter(x=df_tel["sim_time"], y=df_tel["_true_flow_1"], mode="lines", name="✅ True Water Flow (What physics is actually doing)", line=dict(color="#2ca02c", width=2, dash="dash")), row=3, col=1)

        fig.update_layout(
            height=700,
            margin=dict(l=40, r=20, t=40, b=30),
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5)
        )
        st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("Simulation buffer initializing. Click 'Step (1s)' above to begin advancing the process.")

    # -------------------------------------------------------------------------
    # 5. Sensor Statistical Explainability Breakdown
    # -------------------------------------------------------------------------
    if res is not None and res.contributing_sensors:
        st.subheader("🔍 Real-Time Sensor Statistical Explainability")
        st.caption("Top abnormal sensor deviations compared against the learned safe baseline (measured in standard deviations σ):")
        cols = st.columns(min(5, len(res.contributing_sensors)))
        for i, (sensor_name, z_val) in enumerate(res.contributing_sensors):
            with cols[i]:
                st.metric(sensor_name, f"+{z_val:.1f} σ", delta="Abnormal" if z_val > 3.0 else "Normal", delta_color="inverse")
