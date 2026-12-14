"""WaDi Data and Replay Service for INDRA-IIoT Dashboard.

Provides high-performance, memory-safe data access, scenario browsing,
and replay window construction for the real WaDi.A2 benchmark.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

# Paths
PATH_SCORES = "results/wadi/scores.parquet"
PATH_ATTACK = "data/processed/wadi/attack.parquet"
PATH_NORMAL = "data/processed/wadi/normal.parquet"
PATH_METRICS = "results/wadi/model_metrics.json"
PATH_METRICS_CSV = "results/wadi/model_metrics.csv"
PATH_CONFUSION = "results/wadi/confusion_matrices.json"
PATH_SCENARIO_EVAL = "results/wadi/scenario_eval.csv"
PATH_SCENARIO_META = "data/processed/wadi/attack_metadata.json"
PATH_CONFIG = "results/wadi/training_config.json"
PATH_BASELINES = "results/wadi/sensor_baselines.json"
PATH_MANIFEST = "results/wadi/feature_manifest.json"


class WADIDataService:
    """Service layer for WaDi dataset caching, scenario indexing, and replay operations."""

    def __init__(self):
        self._scores_df: Optional[pd.DataFrame] = None
        self._active_sensors: Optional[List[str]] = None
        self._scenarios_df: Optional[pd.DataFrame] = None
        self._manifest: Optional[Dict[str, Any]] = None

    def get_active_sensors(self) -> List[str]:
        """Return list of 93 active WaDi channels."""
        if self._active_sensors is not None:
            return self._active_sensors

        if os.path.exists(PATH_CONFIG):
            with open(PATH_CONFIG, "r") as f:
                cfg = json.load(f)
            self._active_sensors = cfg.get("active_features", [])
        elif os.path.exists(PATH_BASELINES):
            with open(PATH_BASELINES, "r") as f:
                baselines = json.load(f)
            self._active_sensors = list(baselines.keys())
        else:
            self._active_sensors = []

        return self._active_sensors

    def get_sensors_by_stage(self) -> Dict[str, List[str]]:
        """Group 93 active sensors into physical operational stages."""
        active = self.get_active_sensors()
        grouped = {
            "Stage 1: Intake & Raw Water": [],
            "Stage 2: Elevated Reservoir & Chemical Treatment": [],
            "Stage 3: Consumer Distribution Grid & Leak Sensors": [],
        }

        for s in active:
            if s.startswith("1_"):
                grouped["Stage 1: Intake & Raw Water"].append(s)
            elif s.startswith("2_") or s.startswith("2A_") or s.startswith("2B_"):
                grouped["Stage 2: Elevated Reservoir & Chemical Treatment"].append(s)
            else:
                grouped["Stage 3: Consumer Distribution Grid & Leak Sensors"].append(s)

        return grouped

    def load_scores(self) -> pd.DataFrame:
        """Load WaDi evaluation scores parquet (172,801 rows)."""
        if self._scores_df is None:
            if not os.path.exists(PATH_SCORES):
                raise FileNotFoundError(f"Scores artifact not found at {PATH_SCORES}")
            self._scores_df = pd.read_parquet(PATH_SCORES)
            if not np.issubdtype(self._scores_df["timestamp"].dtype, np.datetime64):
                self._scores_df["timestamp"] = pd.to_datetime(self._scores_df["timestamp"])
        return self._scores_df

    def load_downsampled_scores(self, step: int = 15) -> pd.DataFrame:
        """Return evenly downsampled scores for high-performance macro timeline rendering."""
        df = self.load_scores()
        return df.iloc[::step].copy().reset_index(drop=True)

    def load_model_metrics(self) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
        """Load Phase 4 validated model metrics."""
        if not os.path.exists(PATH_METRICS):
            raise FileNotFoundError(f"Model metrics not found at {PATH_METRICS}")
        with open(PATH_METRICS, "r") as f:
            records = json.load(f)
        df = pd.DataFrame(records)
        return records, df

    def load_confusion_matrices(self) -> Dict[str, Any]:
        """Load confusion matrices for all models."""
        if os.path.exists(PATH_CONFUSION):
            with open(PATH_CONFUSION, "r") as f:
                return json.load(f)
        return {}

    def load_scenarios(self) -> pd.DataFrame:
        """Load scenario evaluation table joined with detailed attack metadata."""
        if self._scenarios_df is not None:
            return self._scenarios_df

        if os.path.exists(PATH_SCENARIO_EVAL):
            df_eval = pd.read_csv(PATH_SCENARIO_EVAL)
        else:
            df_eval = pd.DataFrame()

        meta_dict = {}
        if os.path.exists(PATH_SCENARIO_META):
            try:
                with open(PATH_SCENARIO_META, "r") as f:
                    meta = json.load(f)
                for item in meta.get("attacks", []):
                    atk_id = item.get("attack_id")
                    meta_dict[atk_id] = item
            except Exception:
                pass

        if not df_eval.empty:
            df_eval["start"] = pd.to_datetime(df_eval["start"])
            df_eval["end"] = pd.to_datetime(df_eval["end"])
            df_eval["duration_min"] = df_eval["duration_s"] / 60.0

        self._scenarios_df = df_eval
        return self._scenarios_df

    def load_attack_window(
        self,
        t_start: pd.Timestamp,
        t_end: pd.Timestamp,
        sensors: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Load a precise temporal slice of physical sensor readings from attack.parquet."""
        columns_to_load = ["timestamp", "is_anomaly"]
        if sensors:
            columns_to_load.extend(sensors)

        df_all = pd.read_parquet(PATH_ATTACK, columns=columns_to_load if sensors else None)
        if not np.issubdtype(df_all["timestamp"].dtype, np.datetime64):
            df_all["timestamp"] = pd.to_datetime(df_all["timestamp"])

        mask = (df_all["timestamp"] >= t_start) & (df_all["timestamp"] <= t_end)
        return df_all.loc[mask].copy().reset_index(drop=True)

    def get_replay_data(
        self,
        attack_id: int,
        pre_buffer_s: int = 300,
        post_buffer_s: int = 300,
        selected_sensors: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Construct full attack replay window with pre/post buffers and detection markers."""
        df_scenarios = self.load_scenarios()
        scen_rows = df_scenarios[df_scenarios["attack_id"] == attack_id]
        if scen_rows.empty:
            raise ValueError(f"WaDi Attack Scenario #{attack_id} not found in catalog.")

        scen = scen_rows.iloc[0].to_dict()
        t_onset = pd.to_datetime(scen["start"])
        t_end = pd.to_datetime(scen["end"])

        # Replay window
        t_window_start = t_onset - pd.to_timedelta(int(pre_buffer_s), unit="s")
        t_window_end = t_end + pd.to_timedelta(int(post_buffer_s), unit="s")

        # 1. Load scores in window
        df_scores = self.load_scores()
        mask_scores = (df_scores["timestamp"] >= t_window_start) & (df_scores["timestamp"] <= t_window_end)
        sub_scores = df_scores.loc[mask_scores].copy().reset_index(drop=True)

        # 2. Determine target sensors from attack target
        target_str = str(scen.get("target", ""))
        active = self.get_active_sensors()
        matched_sensors = []
        for raw_target in target_str.replace(";", ",").split(","):
            norm_target = raw_target.strip().replace(" ", "_").upper()
            for col in active:
                if norm_target in col.upper():
                    matched_sensors.append(col)

        if not selected_sensors:
            sensors_to_load = list(dict.fromkeys(matched_sensors))
            if len(sensors_to_load) < 3:
                for default_s in ["1_AIT_001_PV", "2_LT_002_PV", "LEAK_DIFF_PRESSURE", "2_MCV_101_CO", "1_FIT_001_PV"]:
                    if default_s in active and default_s not in sensors_to_load:
                        sensors_to_load.append(default_s)
            selected_sensors = sensors_to_load[:6]

        # 3. Load physical sensor telemetry in window
        sub_telemetry = self.load_attack_window(t_window_start, t_window_end, sensors=selected_sensors)

        # 4. Find first detections inside the attack duration [t_onset, t_end]
        mask_attack_period = (sub_scores["timestamp"] >= t_onset) & (sub_scores["timestamp"] <= t_end)
        scores_atk = sub_scores.loc[mask_attack_period]

        threshold_ens = 0.942921
        ens_alerts = scores_atk[scores_atk["score_ensemble"] >= threshold_ens]
        t_first_ensemble = ens_alerts["timestamp"].iloc[0] if not ens_alerts.empty else None

        # Any individual model alert
        ind_alerts = scores_atk[
            (scores_atk["score_if"] >= 0.999995) |
            (scores_atk["score_dbscan"] >= 1.0) |
            (scores_atk["score_ae"] >= 1.0) |
            (scores_atk["score_gmm"] >= 1.0)
        ]
        t_first_model = ind_alerts["timestamp"].iloc[0] if not ind_alerts.empty else None

        delay_s = (t_first_ensemble - t_onset).total_seconds() if t_first_ensemble is not None else None

        return {
            "df_telemetry": sub_telemetry,
            "df_scores": sub_scores,
            "t_window_start": t_window_start,
            "t_window_end": t_window_end,
            "t_onset": t_onset,
            "t_end": t_end,
            "t_first_model": t_first_model,
            "t_first_ensemble": t_first_ensemble,
            "detection_delay_s": delay_s,
            "scenario": scen,
            "active_sensors": selected_sensors,
        }
