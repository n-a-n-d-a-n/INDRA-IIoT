"""Main Streamlit dashboard for INDRA-IIoT."""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import json
import os
import sys
from pathlib import Path

# Add project root to path
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from dashboard.swat_views import (
    render_swat_overview,
    render_swat_timeline,
    render_swat_investigation,
    render_swat_sensor_explorer,
    render_swat_replay,
    render_swat_scenarios,
    render_swat_incidents,
    render_swat_model_intelligence,
    render_swat_presentation,
)
from dashboard.wadi_views import (
    render_wadi_overview,
    render_wadi_timeline,
    render_wadi_investigation,
    render_wadi_sensor_explorer,
    render_wadi_replay,
    render_wadi_scenarios,
    render_wadi_incidents,
    render_wadi_model_intelligence,
    render_wadi_presentation,
)
from src.dashboard.swat_service import SWaTDataService
from src.dashboard.wadi_service import WADIDataService
from src.explainability.swat_explainer import SWaTExplainer
from src.explainability.wadi_explainer import WADIExplainer
from src.explainability.incident import IncidentManager
from dashboard.simulation_view import render_simulation_page

st.set_page_config(
    page_title="INDRA-IIoT Anomaly Detection Dashboard",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .alert-high { border-left-color: #ff4b4b; }
    .alert-medium { border-left-color: #ffa500; }
    .alert-low { border-left-color: #1f77b4; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .mode-badge-real {
        background-color: #0e3a5d;
        color: white;
        padding: 0.35rem 0.75rem;
        border-radius: 0.25rem;
        font-weight: bold;
        display: inline-block;
        margin-bottom: 0.5rem;
    }
    .mode-badge-synth {
        background-color: #5d3a0e;
        color: white;
        padding: 0.35rem 0.75rem;
        border-radius: 0.25rem;
        font-weight: bold;
        display: inline-block;
        margin-bottom: 0.5rem;
    }
    .mode-badge-wadi {
        background-color: #0b5351;
        color: white;
        padding: 0.35rem 0.75rem;
        border-radius: 0.25rem;
        font-weight: bold;
        display: inline-block;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_swat_services():
    """Cache SWaT service, explainer, and incident manager instances."""
    service = SWaTDataService()
    explainer = SWaTExplainer()
    inc_mgr = IncidentManager()
    if not inc_mgr.incidents:
        inc_mgr.seed_default_incidents()
    return service, explainer, inc_mgr


@st.cache_resource
def get_wadi_services():
    """Cache WaDi service, explainer, and incident manager instances."""
    service = WADIDataService()
    explainer = WADIExplainer()
    inc_mgr = IncidentManager(storage_path="results/wadi/incidents.json")
    if not inc_mgr.incidents:
        inc_mgr.seed_default_wadi_incidents()
    return service, explainer, inc_mgr


def load_data():
    """Load synthetic dataset and anomaly events."""
    data_path = "data/raw/synthetic/synthetic_dataset.parquet"
    events_path = "data/raw/synthetic/anomaly_events.csv"

    if not os.path.exists(data_path):
        return None, None

    df = pd.read_parquet(data_path)
    events = pd.read_csv(events_path) if os.path.exists(events_path) else pd.DataFrame()
    return df, events


def load_evaluation_results():
    """Load evaluation results if available."""
    paths_to_check = [
        "reports/evaluation_results.json",
        "models/synthetic/evaluation_results.json",
        "results/swat/model_metrics.json"
    ]
    for p in paths_to_check:
        if os.path.exists(p):
            try:
                with open(p, 'r') as f:
                    return json.load(f)
            except Exception:
                continue
    return None


def main():
    st.markdown('<div class="main-header">🏭 INDRA-IIoT Dashboard</div>', unsafe_allow_html=True)
    st.markdown("**Intelligent Networked Detection & Resilient Analytics for Industrial IoT**")

    # Sidebar: Mode Selection
    with st.sidebar:
        st.header("Operating Mode")
        app_mode = st.radio(
            "Select Pipeline Mode",
            [
                "🎮 Interactive Process Simulator",
                "🏭 Real SWaT Benchmark",
                "💧 Real WaDi.A2 Benchmark",
                "🧪 Synthetic Demo",
                "⚡ Telemetry Protocol Stream",
            ],
            index=0,
            help="Switch between the live interactive process digital twin, validated SWaT and WaDi.A2 physical testbed benchmarks, synthetic baseline viewer, or the streaming protocol adapter."
        )
        st.divider()

        with st.expander("💡 New User Guide: Which mode do I choose?", expanded=False):
            st.markdown("""
            **👋 Welcome! Here is what each option does in simple words:**
            
            1. **🎮 Interactive Simulator (Start Here!):**
               * You are in the driver's seat of a virtual water plant.
               * Turn pumps on/off, change valve positions, and launch cyber attacks to see the AI sound alarms in real time!
            
            2. **🏭 Real SWaT Benchmark:**
               * Real-world cyber attack dataset from a real Singapore water treatment testbed.
               * View how AI detected 31 real physical attacks.
            
            3. **💧 Real WaDi.A2 Benchmark:**
               * Real-world cyber attack dataset from a consumer water distribution grid.
            
            4. **🧪 Synthetic Demo:**
               * Baseline machine learning evaluation data.
            
            5. **⚡ Telemetry Protocol Stream:**
               * Technical demonstration of industrial network packet validation.
            """)

    # Route based on selected Operating Mode
    if app_mode == "🎮 Interactive Process Simulator":
        with st.sidebar:
            st.markdown('<div class="mode-badge-synth" style="background-color:#1e3d59;">🎮 SIMULATOR ACTIVE</div>', unsafe_allow_html=True)
            st.header("Simulation Settings")
            st.info("Operating 2-Train Water Treatment digital twin with real-time multi-model anomaly inference and fault injection.")
            st.divider()
            st.caption("🔒 Mathematical dynamic simulation. No live physical PLC connection.")

        render_simulation_page()

    elif app_mode == "🏭 Real SWaT Benchmark":
        service, explainer, inc_mgr = get_swat_services()

        with st.sidebar:
            st.markdown('<div class="mode-badge-real">🏭 REAL SWAT ACTIVE</div>', unsafe_allow_html=True)
            st.header("SWaT Navigation")
            swat_page = st.radio(
                "Select SWaT Module",
                [
                    "🏭 System Overview",
                    "📈 Anomaly Timeline & Scores",
                    "🔍 Anomaly Investigation & Explanation",
                    "📡 Physical Sensor Explorer",
                    "⏪ Attack Event Replay",
                    "📖 Attack Scenario Explorer",
                    "🚨 Incident Lifecycle & Reports",
                    "📋 Model Intelligence",
                    "🎬 Guided Demonstration Walkthrough",
                ],
                index=0
            )

            st.divider()
            st.subheader("SWaT Benchmark Status")
            if os.path.exists("data/processed/swat/attack.parquet") and os.path.exists("results/swat/scores.parquet"):
                st.success("✅ Real SWaT Parquet Ingested")
            else:
                st.warning("⚠️ Proprietary SWaT Parquet Absent (Aggregate Metrics Only)")
            st.write("• Evaluation Rows: `449,919`")
            st.write("• Monitored Channels: `40 active`")
            st.write("• Attack Scenarios: `31 cataloged`")
            st.write("• Ensemble Threshold: `0.4533`")
            st.write("• Ensemble ROC-AUC: `0.8332`")
            st.caption("🔒 Unsupervised discipline strictly enforced.")

        if swat_page == "🏭 System Overview":
            render_swat_overview(service)
        elif swat_page == "📈 Anomaly Timeline & Scores":
            render_swat_timeline(service)
        elif swat_page == "🔍 Anomaly Investigation & Explanation":
            render_swat_investigation(service, explainer, inc_mgr)
        elif swat_page == "📡 Physical Sensor Explorer":
            render_swat_sensor_explorer(service, explainer)
        elif swat_page == "⏪ Attack Event Replay":
            render_swat_replay(service)
        elif swat_page == "📖 Attack Scenario Explorer":
            render_swat_scenarios(service)
        elif swat_page == "🚨 Incident Lifecycle & Reports":
            render_swat_incidents(inc_mgr, explainer, service)
        elif swat_page == "📋 Model Intelligence":
            render_swat_model_intelligence(service)
        elif swat_page == "🎬 Guided Demonstration Walkthrough":
            render_swat_presentation(service, explainer, inc_mgr)

    elif app_mode == "💧 Real WaDi.A2 Benchmark":
        service, explainer, inc_mgr = get_wadi_services()

        with st.sidebar:
            st.markdown('<div class="mode-badge-wadi">💧 REAL WADI ACTIVE</div>', unsafe_allow_html=True)
            st.header("WaDi Navigation")
            wadi_page = st.radio(
                "Select WaDi Module",
                [
                    "💧 System Overview",
                    "📈 Anomaly Timeline & Scores",
                    "🔍 Anomaly Investigation & Explanation",
                    "📡 Physical Sensor Explorer",
                    "⏪ Attack Event Replay",
                    "📖 Attack Scenario Explorer",
                    "🚨 Incident Lifecycle & Reports",
                    "📋 Model Intelligence",
                    "🎬 Guided Demonstration Walkthrough",
                ],
                index=0
            )

            st.divider()
            st.subheader("WaDi Benchmark Status")
            if os.path.exists("data/processed/wadi/attack.parquet") and os.path.exists("results/wadi/scores.parquet"):
                st.success("✅ Real WaDi.A2 Parquet Ingested")
            else:
                st.warning("⚠️ Proprietary WaDi Parquet Absent (Aggregate Metrics Only)")
            st.write("• Evaluation Rows: `172,801`")
            st.write("• Monitored Channels: `93 active`")
            st.write("• Attack Scenarios: `14 cataloged`")
            st.write("• Ensemble Threshold: `0.9429`")
            st.write("• Isolation Forest ROC: `0.7551`")
            st.caption("🔒 Unsupervised discipline strictly enforced.")

        if wadi_page == "💧 System Overview":
            render_wadi_overview(service)
        elif wadi_page == "📈 Anomaly Timeline & Scores":
            render_wadi_timeline(service)
        elif wadi_page == "🔍 Anomaly Investigation & Explanation":
            render_wadi_investigation(service, explainer, inc_mgr)
        elif wadi_page == "📡 Physical Sensor Explorer":
            render_wadi_sensor_explorer(service, explainer)
        elif wadi_page == "⏪ Attack Event Replay":
            render_wadi_replay(service)
        elif wadi_page == "📖 Attack Scenario Explorer":
            render_wadi_scenarios(service)
        elif wadi_page == "🚨 Incident Lifecycle & Reports":
            render_wadi_incidents(inc_mgr, explainer, service)
        elif wadi_page == "📋 Model Intelligence":
            render_wadi_model_intelligence(service)
        elif wadi_page == "🎬 Guided Demonstration Walkthrough":
            render_wadi_presentation(service, explainer, inc_mgr)

    elif app_mode == "⚡ Telemetry Protocol Stream":
        with st.sidebar:
            st.markdown('<div class="mode-badge-real" style="background-color:#0d47a1;">⚡ PROTOCOL ACTIVE</div>', unsafe_allow_html=True)
            st.header("Stream Controls")
            st.info("Demonstrating isolated streaming schema validation, rejected message auditing, and TCP socket stream.")
            st.divider()
            st.caption("🔒 Operates strictly on local loopback / simulation. No live PLC hardware connection.")

        render_telemetry_stream_page()

    else:
        # SYNTHETIC DEMO MODE (Preserved 100%)
        with st.sidebar:
            st.markdown('<div class="mode-badge-synth">🧪 SYNTHETIC ACTIVE</div>', unsafe_allow_html=True)
            st.header("Navigation")
            synth_page = st.radio(
                "Select Page",
                [
                    "📊 System Overview",
                    "📈 Live Anomaly Timeline",
                    "🔍 Anomaly Investigation",
                    "🔗 Sensor Relationships",
                    "📋 Model Comparison",
                    "🌊 Drift Monitoring",
                    "🛡️ Robustness Testing"
                ]
            )

            st.divider()
            st.subheader("Data Status")
            df, events = load_data()
            if df is not None:
                st.success(f"✅ Dataset loaded: {len(df)} samples, {len(df.columns)} columns")
                st.info(f"📊 Anomaly events: {len(events)}")
            else:
                st.warning("⚠️ No dataset found. Generate with:")
                st.code("python -m src.data.generator.generate")

            st.divider()
            st.subheader("Model Status")
            eval_results = load_evaluation_results()
            if eval_results:
                st.success("✅ Evaluation results available")
            else:
                st.info("ℹ️ No evaluation results yet")

        # Route to synthetic pages
        if synth_page == "📊 System Overview":
            render_overview_page(df, events, eval_results)
        elif synth_page == "📈 Live Anomaly Timeline":
            render_timeline_page(df, events)
        elif synth_page == "🔍 Anomaly Investigation":
            render_investigation_page(df, events)
        elif synth_page == "🔗 Sensor Relationships":
            render_relationships_page(df)
        elif synth_page == "📋 Model Comparison":
            render_model_comparison_page(eval_results)
        elif synth_page == "🌊 Drift Monitoring":
            render_drift_page()
        elif synth_page == "🛡️ Robustness Testing":
            render_robustness_page()



def render_telemetry_stream_page():
    """Render Safe Industrial Telemetry Ingestion & Protocol Stream (Phase 7)."""
    import time
    from src.telemetry.adapter import TelemetryIngestionAdapter, TelemetrySourceType

    st.markdown("### ⚡ Safe Industrial Telemetry Ingestion & Protocol Demonstration")
    st.caption("Isolated, schema-validated streaming telemetry ingestion, out-of-order quarantine, and TCP network adapter.")

    # Distinct visible source indicator
    st.markdown("""
    <div style="background-color:#0d47a1; color:white; padding:0.6rem 1.2rem; border-radius:0.4rem; font-weight:bold; margin-bottom:1rem; display:flex; align-items:center; justify-content:space-between;">
        <span>⚡ PROTOCOL STREAM ADAPTER: ACTIVE (TCP PORT 9099 / LOCAL LOOPBACK)</span>
        <span style="font-size:0.85rem; font-weight:normal; background:rgba(255,255,255,0.2); padding:0.2rem 0.5rem; border-radius:3px;">ISOLATED SANDBOX</span>
    </div>
    """, unsafe_allow_html=True)

    if "telemetry_adapter" not in st.session_state:
        st.session_state.telemetry_adapter = TelemetryIngestionAdapter(
            max_buffer_size=500,
            source_type=TelemetrySourceType.PROTOCOL_STREAM,
            allow_out_of_order=False
        )

    adapter: TelemetryIngestionAdapter = st.session_state.telemetry_adapter
    stats = adapter.get_statistics()

    # KPI Statistics Row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Ingested Packets", f"{stats['total_received']:,}")
    with col2:
        st.metric("Buffered Valid Observations", f"{stats['buffered_count']:,} / {stats['buffer_capacity']}")
    with col3:
        st.metric("Rejected Malformed Packets", f"{stats['rejected_count']:,}", delta="Schema Enforced" if stats['rejected_count'] > 0 else "0", delta_color="inverse")
    with col4:
        st.metric("Quarantined Out-of-Order", f"{stats['quarantined_out_of_order']:,}", delta="Strict Monotonic" if stats['quarantined_out_of_order'] > 0 else "0", delta_color="inverse")

    st.markdown("---")
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("Interactive Telemetry Packet Injector")
        st.caption("Test real-time schema validation, type checking, and timestamp quarantine.")

        btn_c1, btn_c2 = st.columns(2)
        with btn_c1:
            if st.button("📤 Inject Valid SWaT Telemetry", use_container_width=True):
                ts = time.time()
                adapter.ingest({
                    "timestamp": ts,
                    "source_id": "EDGE_SIM_PLC101",
                    "dataset_id": "swat",
                    "signal_name": "FIT101",
                    "value": 2.451,
                    "quality": "GOOD",
                    "unit": "m3/h"
                })
                st.success("Valid SWaT telemetry packet ingested!")

            if st.button("📤 Inject Valid WaDi Telemetry", use_container_width=True):
                ts = time.time()
                adapter.ingest({
                    "timestamp": ts,
                    "source_id": "EDGE_SIM_WADI_PUMP",
                    "dataset_id": "wadi",
                    "signal_name": "1_FIT_001_PV",
                    "value": 1.884,
                    "quality": "GOOD",
                    "unit": "m3/h"
                })
                st.success("Valid WaDi telemetry packet ingested!")

        with btn_c2:
            if st.button("⚠️ Inject Malformed Packet (Invalid Type)", use_container_width=True):
                adapter.ingest({
                    "timestamp": time.time(),
                    "source_id": "TEST_INVALID",
                    "signal_name": "P101",
                    "value": "STRING_NOT_FLOAT",
                    "quality": "INVALID_QUALITY"
                })
                st.error("Malformed packet rejected by schema validator!")

            if st.button("⛔ Inject Out-of-Order Packet", use_container_width=True):
                adapter.ingest({
                    "timestamp": time.time() - 120.0,
                    "source_id": "TEST_TIME_GAP",
                    "signal_name": "LIT101",
                    "value": 50.0,
                    "quality": "GOOD"
                })
                st.warning("Out-of-order packet routed to quarantine log!")

    with col_right:
        st.subheader("Source Origin Integrity Matrix")
        st.markdown("""
        | Data Source Category | Ingestion Channel | Real Hardware Connected? | Integrity Status |
        |---|---|---|---|
        | **SWaT Testbed** | Historical Parquet Replay | ❌ Offline Benchmark | Authenticated iTrust Dataset |
        | **WaDi.A2 Testbed** | Historical Parquet Replay | ❌ Offline Benchmark | Authenticated iTrust Dataset |
        | **Synthetic Simulator** | In-Process Python Generator | ❌ In-Memory Model | Procedural Multi-Train ICS |
        | **Protocol Adapter** | TCP Socket / JSON Stream | ❌ Localhost Loopback | Verified Schema Ingestion |
        """)
        st.info("🔒 **Industrial Readiness Disclosure:** INDRA-IIoT does NOT connect directly to live operational PLCs, physical RTUs, or critical production control networks.")

    # Data Tables
    st.markdown("---")
    st.subheader("Buffered Valid Telemetry Stream (FIFO Circular Buffer)")
    df_buf = adapter.to_dataframe()
    if not df_buf.empty:
        st.dataframe(df_buf.tail(15), use_container_width=True)
    else:
        st.info("Buffer empty. Click an injection button above or stream packets over TCP port 9099.")

    if adapter.rejection_log:
        st.subheader("Rejection & Quarantine Audit Trail")
        rej_records = []
        for r in list(adapter.rejection_log)[-10:]:
            rej_records.append({
                "Received At (UTC)": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(r.received_at)),
                "Source ID": r.source_ip_or_id,
                "Rejection Reason": r.reason,
                "Raw Payload": str(r.raw_payload)[:80],
            })
        st.dataframe(pd.DataFrame(rej_records), use_container_width=True)


def render_overview_page(df, events, eval_results):
    """System Overview page."""
    st.header("📊 System Overview")

    if df is None:
        st.warning("No data loaded. Please generate the synthetic dataset first.")
        return

    # Top metrics row
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("Total Samples", f"{len(df):,}")
    with col2:
        anomaly_frac = df.get('is_anomaly', pd.Series([0])).mean()
        st.metric("Anomaly Rate", f"{anomaly_frac:.2%}")
    with col3:
        n_sensors = len([c for c in df.columns if c not in ['timestamp', 'operating_mode', 'is_anomaly', 'anomaly_type', 'anomaly_id']])
        st.metric("Sensors", n_sensors)
    with col4:
        duration_h = (df['timestamp'].max() - df['timestamp'].min()).total_seconds() / 3600
        st.metric("Duration", f"{duration_h:.1f} hrs")
    with col5:
        n_events = len(events) if events is not None else 0
        st.metric("Anomaly Events", n_events)

    st.divider()

    # Operating mode distribution
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Operating Mode Distribution")
        mode_counts = df['operating_mode'].value_counts()
        fig = px.pie(values=mode_counts.values, names=mode_counts.index, title="Operating Regimes")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Anomaly Types")
        if len(events) > 0:
            type_counts = events['anomaly_type'].value_counts()
            fig = px.bar(x=type_counts.index, y=type_counts.values, title="Injected Anomaly Types")
            fig.update_layout(xaxis_title="Type", yaxis_title="Count")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No anomaly events to display")

    # Recent anomaly timeline
    st.subheader("Recent Anomaly Activity")
    if 'is_anomaly' in df.columns and df['is_anomaly'].any():
        # Show last 1000 samples anomaly score timeline
        recent = df.tail(1000)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=recent['timestamp'],
            y=recent['is_anomaly'].astype(int),
            mode='markers',
            marker=dict(color='red', size=4),
            name='Anomalies'
        ))
        fig.update_layout(
            title="Anomaly Occurrences (Last 1000 Samples)",
            xaxis_title="Time",
            yaxis_title="Anomaly",
            height=300
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No anomalies in recent data")

    # Sensor snapshot
    st.subheader("Key Sensor Snapshot (Latest)")
    sensor_cols = [c for c in df.columns if c.startswith(('FIT_', 'PIT_', 'LIT_', 'TIT_', 'AIT_')) and not c.endswith(('_SPD', '_01', '_02'))][:10]
    if sensor_cols:
        latest = df[sensor_cols].iloc[-1]
        cols = st.columns(min(5, len(sensor_cols)))
        for i, (sensor, value) in enumerate(latest.items()):
            with cols[i % 5]:
                st.metric(sensor, f"{value:.2f}")


def render_timeline_page(df, events):
    """Live Anomaly Timeline page."""
    st.header("📈 Live Anomaly Timeline")

    if df is None:
        st.warning("No data loaded.")
        return

    # Time range selector
    col1, col2 = st.columns(2)
    with col1:
        start_idx = st.slider("Start Sample", 0, len(df)-100, 0)
    with col2:
        window = st.slider("Window Size", 100, min(10000, len(df)), 2000)

    end_idx = min(start_idx + window, len(df))
    window_df = df.iloc[start_idx:end_idx]

    # Sensor selector
    sensor_cols = [c for c in window_df.columns if c.startswith(('FIT_', 'PIT_', 'LIT_', 'TIT_', 'AIT_')) and pd.api.types.is_numeric_dtype(window_df[c])]
    selected_sensors = st.multiselect(
        "Select Sensors to Plot",
        sensor_cols,
        default=sensor_cols[:4] if len(sensor_cols) >= 4 else sensor_cols
    )

    if selected_sensors:
        # Create subplots
        fig = make_subplots(
            rows=len(selected_sensors), cols=1,
            shared_xaxes=True,
            vertical_spacing=0.02,
            subplot_titles=selected_sensors
        )

        for i, sensor in enumerate(selected_sensors):
            fig.add_trace(
                go.Scatter(
                    x=window_df['timestamp'],
                    y=window_df[sensor],
                    mode='lines',
                    line=dict(width=0.8),
                    name=sensor,
                    showlegend=False
                ),
                row=i+1, col=1
            )

            # Highlight anomalies
            if 'is_anomaly' in window_df.columns:
                anom_mask = window_df['is_anomaly']
                if anom_mask.any():
                    fig.add_trace(
                        go.Scatter(
                            x=window_df.loc[anom_mask, 'timestamp'],
                            y=window_df.loc[anom_mask, sensor],
                            mode='markers',
                            marker=dict(color='red', size=6, symbol='x'),
                            name=f'{sensor} Anomalies',
                            showlegend=(i==0)
                        ),
                        row=i+1, col=1
                    )

        fig.update_layout(height=200 * len(selected_sensors), title_text="Sensor Readings with Anomalies")
        st.plotly_chart(fig, use_container_width=True)

    # Anomaly score timeline (placeholder - would come from model)
    st.subheader("Anomaly Score Timeline (Placeholder)")
    st.info("Run model inference to generate anomaly scores for this timeline.")

    # Event table
    if len(events) > 0:
        st.subheader("Anomaly Events in Window")
        window_events = events[
            (events['start_idx'] >= start_idx) & (events['start_idx'] < end_idx)
        ]
        if len(window_events) > 0:
            st.dataframe(window_events[['anomaly_id', 'anomaly_type', 'affected_sensor', 'severity', 'start_time', 'end_time']])
        else:
            st.info("No anomaly events in selected window")


def render_investigation_page(df, events):
    """Anomaly Investigation page."""
    st.header("🔍 Anomaly Investigation")

    if df is None or events is None or len(events) == 0:
        st.warning("No anomaly events available for investigation.")
        return

    # Event selector
    event_idx = st.selectbox(
        "Select Anomaly Event",
        range(len(events)),
        format_func=lambda i: f"{events.iloc[i]['anomaly_id']} - {events.iloc[i]['anomaly_type']} - {events.iloc[i]['affected_sensor']}"
    )

    event = events.iloc[event_idx]

    # Event details
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Anomaly ID", event['anomaly_id'])
        st.metric("Type", event['anomaly_type'])
    with col2:
        st.metric("Severity", event['severity'].upper())
        st.metric("Magnitude", f"{event['magnitude']:.2f}")
    with col3:
        st.metric("Start Time", str(event['start_time']))
        st.metric("End Time", str(event['end_time']))

    st.divider()

    # Sensor readings around event
    st.subheader("Sensor Readings Around Event")
    start_idx = max(0, event['start_idx'] - 300)
    end_idx = min(len(df), event['end_idx'] + 300)
    context_df = df.iloc[start_idx:end_idx]

    affected_sensors = event['affected_sensor'].split(',')
    sensor_cols = [c for c in context_df.columns if any(s in c for s in affected_sensors) and pd.api.types.is_numeric_dtype(context_df[c])]

    if sensor_cols:
        selected = st.multiselect("Sensors to Plot", sensor_cols, default=sensor_cols[:3])
        if selected:
            fig = go.Figure()
            for sensor in selected:
                fig.add_trace(go.Scatter(
                    x=context_df['timestamp'],
                    y=context_df[sensor],
                    mode='lines',
                    name=sensor
                ))

            # Highlight anomaly window
            fig.add_vrect(
                x0=str(event['start_time']), x1=str(event['end_time']),
                fillcolor="red", opacity=0.1, line_width=0,
            )
            fig.add_annotation(
                x=str(event['start_time']), y=1, yref="paper",
                text="Anomaly Window", showarrow=False,
                font=dict(color="red", size=10),
                xanchor="left", yanchor="top"
            )

            fig.update_layout(height=400, title="Sensor Behavior During Anomaly")
            st.plotly_chart(fig, use_container_width=True)

    # Explanation placeholder
    st.subheader("AI Explanation (Placeholder)")
    st.info("""
    **ANOMALY DETECTED**
    
    Severity: HIGH
    Anomaly Score: 0.91
    Model Agreement: 3/4
    
    Primary contributing sensor: FIT_101
    Deviation: +4.1 standard deviations from learned baseline
    Supporting sensors: PIT_201, MV_301
    
    Temporal evidence: Deviation persisted for 18 seconds.
    
    Interpretation: FIT_101 shows a sustained deviation from its learned normal operating behavior accompanied by correlated changes in PIT_201.
    
    Recommended action: Investigate the affected process and verify sensor/actuator state.
    """)


def render_relationships_page(df):
    """Sensor Relationships page."""
    st.header("🔗 Sensor Relationships")

    if df is None:
        st.warning("No data loaded.")
        return

    # Correlation heatmap
    st.subheader("Sensor Correlation Matrix")
    sensor_cols = [c for c in df.columns if c.startswith(('FIT_', 'PIT_', 'LIT_', 'TIT_', 'AIT_')) and pd.api.types.is_numeric_dtype(df[c])]
    
    # Limit to first 20 for performance
    subset = sensor_cols[:20]
    corr = df[subset].corr()

    fig = px.imshow(
        corr.values,
        x=subset, y=subset,
        color_continuous_scale="RdBu",
        zmin=-1, zmax=1,
        title="Sensor Correlations (Subset)"
    )
    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)

    # Sensor network graph placeholder
    st.subheader("Sensor Relationship Graph (Placeholder)")
    st.info("Network graph showing physical sensor relationships would appear here.")

    # Cross-sensor scatter
    st.subheader("Cross-Sensor Scatter Plot")
    col1, col2 = st.columns(2)
    with col1:
        x_sensor = st.selectbox("X Axis", sensor_cols, index=0)
    with col2:
        y_sensor = st.selectbox("Y Axis", sensor_cols, index=1 if len(sensor_cols) > 1 else 0)

    if x_sensor != y_sensor:
        fig = px.scatter(
            df.sample(min(5000, len(df))),
            x=x_sensor, y=y_sensor,
            color='operating_mode' if 'operating_mode' in df.columns else None,
            title=f"{x_sensor} vs {y_sensor}",
            opacity=0.5
        )
        st.plotly_chart(fig, use_container_width=True)


def render_model_comparison_page(eval_results):
    """Model Comparison page."""
    st.header("📋 Model Comparison")

    if eval_results is None:
        st.warning("No evaluation results available. Run experiments first.")
        st.code("""
# Run baseline experiments
python -m experiments.baseline.run --config configs/synthetic.yaml

# Or run full experiment suite
python -m src.evaluation.run_experiment --config configs/synthetic.yaml
        """)
        return

    # Create comparison table
    data = []
    for model_name, result in eval_results.items():
        if 'detection' in result:
            data.append({
                'Model': model_name,
                'ROC-AUC': result['detection'].get('roc_auc', 'N/A'),
                'PR-AUC': result['detection'].get('pr_auc', 'N/A'),
                'Precision': result['detection'].get('precision', 'N/A'),
                'Recall': result['detection'].get('recall', 'N/A'),
                'F1': result['detection'].get('f1', 'N/A'),
                'FPR': result['detection'].get('fpr', 'N/A'),
            })

    if data:
        df_comp = pd.DataFrame(data)
        st.dataframe(df_comp, use_container_width=True)

        # Bar chart
        fig = px.bar(
            df_comp.melt(id_vars='Model', value_vars=['ROC-AUC', 'PR-AUC', 'F1']),
            x='Model', y='value', color='variable',
            barmode='group', title='Model Performance Comparison'
        )
        st.plotly_chart(fig, use_container_width=True)

    # Latency comparison
    st.subheader("Latency Comparison")
    latency_data = []
    for model_name, result in eval_results.items():
        if 'latency' in result and result['latency']:
            latency_data.append({
                'Model': model_name,
                'Mean (ms)': result['latency'].get('mean_latency_ms', 0),
                'P95 (ms)': result['latency'].get('p95_latency_ms', 0),
                'P99 (ms)': result['latency'].get('p99_latency_ms', 0),
            })

    if latency_data:
        df_lat = pd.DataFrame(latency_data)
        fig = px.bar(
            df_lat.melt(id_vars='Model', value_vars=['Mean (ms)', 'P95 (ms)', 'P99 (ms)']),
            x='Model', y='value', color='variable',
            barmode='group', title='Inference Latency Comparison'
        )
        st.plotly_chart(fig, use_container_width=True)

    # Target latency indicator
    st.subheader("Latency Target: <100 ms per sample")
    if latency_data:
        for row in latency_data:
            status = "✅ PASS" if row['P99 (ms)'] < 100 else "❌ FAIL"
            st.write(f"{row['Model']}: P99 = {row['P99 (ms)']:.1f} ms {status}")


def render_drift_page():
    """Drift Monitoring page."""
    st.header("🌊 Drift Monitoring")
    st.info("Drift detection and adaptation monitoring would be displayed here after running drift experiments.")
    
    st.subheader("Drift Events (Placeholder)")
    drift_data = pd.DataFrame({
        'Timestamp': ['2026-01-01 12:34:56', '2026-01-01 14:22:10'],
        'Type': ['Gradual Sensor Drift', 'Operating Regime Shift'],
        'Affected Features': ['FIT_101', 'PIT_201, MV_301'],
        'Status': ['Confirmed', 'Stabilizing'],
        'Adaptation': ['Pending', 'Triggered']
    })
    st.dataframe(drift_data)


def render_robustness_page():
    """Robustness Testing page."""
    st.header("🛡️ Robustness Testing")
    st.info("Robustness test results would be displayed here after running perturbation experiments.")

    st.subheader("Performance Degradation (Placeholder)")
    robustness_data = pd.DataFrame({
        'Perturbation': ['Gaussian Noise', 'Sensor Bias', 'Sensor Scaling', 'Missing Data', 'Coordinated Attack'],
        'Clean AUC': [0.92, 0.92, 0.92, 0.92, 0.92],
        'Perturbed AUC': [0.88, 0.85, 0.79, 0.82, 0.71],
        'AUC Drop': [0.04, 0.07, 0.13, 0.10, 0.21],
        'FPR Increase': [0.02, 0.05, 0.08, 0.06, 0.15]
    })
    st.dataframe(robustness_data)

    fig = px.bar(robustness_data, x='Perturbation', y=['Clean AUC', 'Perturbed AUC'],
                 barmode='group', title='AUC Under Perturbations')
    st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()