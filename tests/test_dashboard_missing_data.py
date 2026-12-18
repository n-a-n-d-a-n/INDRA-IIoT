"""Regression tests for graceful missing-data handling across dashboard pages.

These tests verify via monkeypatched non-existent paths and isolated Streamlit AppTest
that missing proprietary SWaT/WaDi artifacts never expose raw tracebacks to users,
while Interactive Process Simulator and Telemetry Protocol Stream operate cleanly.
"""
from __future__ import annotations

import os
from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

import dashboard.swat_views as swat_views
import dashboard.wadi_views as wadi_views
import src.dashboard.swat_service as swat_service_mod
import src.dashboard.wadi_service as wadi_service_mod
from src.dashboard.swat_service import SWaTDataService
from src.dashboard.wadi_service import WADIDataService
from src.explainability.incident import IncidentManager
from src.explainability.swat_explainer import SWaTExplainer
from src.explainability.wadi_explainer import WADIExplainer

pytestmark = pytest.mark.unit


def test_swat_views_graceful_missing_data(monkeypatch, tmp_path):
    """Verify SWaT dashboard pages display setup warnings instead of crashing when files are absent."""
    missing = str(tmp_path / "does_not_exist")
    monkeypatch.setattr(swat_views, "SWAT_PATH_SCORES", os.path.join(missing, "scores.parquet"))
    monkeypatch.setattr(swat_views, "SWAT_PATH_ATTACK", os.path.join(missing, "attack.parquet"))
    monkeypatch.setattr(swat_views, "SWAT_PATH_SCENARIO_EVAL", os.path.join(missing, "scenario_eval.csv"))
    monkeypatch.setattr(swat_views, "SWAT_PATH_METRICS", os.path.join(missing, "model_metrics.json"))
    monkeypatch.setattr(swat_service_mod, "PATH_SCORES", os.path.join(missing, "scores.parquet"))
    monkeypatch.setattr(swat_service_mod, "PATH_ATTACK", os.path.join(missing, "attack.parquet"))
    monkeypatch.setattr(swat_service_mod, "PATH_SCENARIO_EVAL", os.path.join(missing, "scenario_eval.csv"))
    monkeypatch.setattr(swat_service_mod, "PATH_CONFIG", os.path.join(missing, "training_config.json"))
    monkeypatch.setattr(swat_service_mod, "PATH_BASELINES", os.path.join(missing, "sensor_baselines.json"))

    captured_warnings = []
    captured_infos = []
    monkeypatch.setattr(swat_views.st, "warning", lambda msg: captured_warnings.append(str(msg)))
    monkeypatch.setattr(swat_views.st, "info", lambda msg: captured_infos.append(str(msg)))
    monkeypatch.setattr(swat_views.st, "markdown", lambda *a, **kw: None)
    monkeypatch.setattr(swat_views.st, "caption", lambda *a, **kw: None)

    svc = SWaTDataService()
    exp = SWaTExplainer()
    inc_mgr = IncidentManager(storage_path=str(tmp_path / "swat_inc.json"))

    # None of these should raise FileNotFoundError / AttributeError / KeyError
    swat_views.render_swat_timeline(svc)
    swat_views.render_swat_investigation(svc, exp, inc_mgr)
    swat_views.render_swat_sensor_explorer(svc, exp)
    swat_views.render_swat_replay(svc)
    swat_views.render_swat_scenarios(svc)
    swat_views.render_swat_model_intelligence(svc)

    assert len(captured_warnings) == 6
    assert all("SWaT" in w for w in captured_warnings)
    assert any("data/README.md" in info and "docs/reproducibility.md" in info for info in captured_infos)


def test_wadi_views_graceful_missing_data(monkeypatch, tmp_path):
    """Verify WaDi dashboard pages display setup warnings instead of crashing when files are absent."""
    missing = str(tmp_path / "does_not_exist")
    monkeypatch.setattr(wadi_views, "WADI_PATH_SCORES", os.path.join(missing, "scores.parquet"))
    monkeypatch.setattr(wadi_views, "WADI_PATH_ATTACK", os.path.join(missing, "attack.parquet"))
    monkeypatch.setattr(wadi_views, "WADI_PATH_SCENARIO_EVAL", os.path.join(missing, "scenario_eval.csv"))
    monkeypatch.setattr(wadi_views, "WADI_PATH_METRICS", os.path.join(missing, "model_metrics.json"))
    monkeypatch.setattr(wadi_service_mod, "PATH_SCORES", os.path.join(missing, "scores.parquet"))
    monkeypatch.setattr(wadi_service_mod, "PATH_ATTACK", os.path.join(missing, "attack.parquet"))
    monkeypatch.setattr(wadi_service_mod, "PATH_SCENARIO_EVAL", os.path.join(missing, "scenario_eval.csv"))
    monkeypatch.setattr(wadi_service_mod, "PATH_CONFIG", os.path.join(missing, "training_config.json"))
    monkeypatch.setattr(wadi_service_mod, "PATH_BASELINES", os.path.join(missing, "sensor_baselines.json"))

    captured_warnings = []
    captured_infos = []
    monkeypatch.setattr(wadi_views.st, "warning", lambda msg: captured_warnings.append(str(msg)))
    monkeypatch.setattr(wadi_views.st, "info", lambda msg: captured_infos.append(str(msg)))
    monkeypatch.setattr(wadi_views.st, "markdown", lambda *a, **kw: None)
    monkeypatch.setattr(wadi_views.st, "caption", lambda *a, **kw: None)

    svc = WADIDataService()
    exp = WADIExplainer()
    inc_mgr = IncidentManager(storage_path=str(tmp_path / "wadi_inc.json"))

    wadi_views.render_wadi_timeline(svc)
    wadi_views.render_wadi_investigation(svc, exp, inc_mgr)
    wadi_views.render_wadi_sensor_explorer(svc, exp)
    wadi_views.render_wadi_replay(svc)
    wadi_views.render_wadi_scenarios(svc)
    wadi_views.render_wadi_model_intelligence(svc)

    assert len(captured_warnings) == 6
    assert all("WaDi" in w for w in captured_warnings)
    assert any("data/README.md" in info and "docs/reproducibility.md" in info for info in captured_infos)


def test_simulator_and_protocol_modes_startup_without_datasets():
    """Verify default Interactive Simulator and Telemetry Protocol Stream load cleanly via AppTest."""
    script = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    at = AppTest.from_file(str(script), default_timeout=60).run()
    assert len(at.exception) == 0

    at.radio[0].set_value("⚡ Telemetry Protocol Stream").run()
    assert len(at.exception) == 0
