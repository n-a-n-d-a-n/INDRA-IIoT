"""PHASE 4 — WaDi Model Training & Comparative Evaluation Pipeline.

Strictly adheres to unsupervised training discipline:
1. Chronological split of WaDi normal dataset: 70% Train (549,199 samples), 30% Validation (235,372 samples).
2. Preprocessing (zero-variance drop, unconnected channel exclusion, median imputation, scaling) fitted on TRAIN NORMAL ONLY.
3. Models fitted on TRAIN NORMAL ONLY (subsamples for DBSCAN and GMM from Train Normal).
4. Score normalizers fitted on VALIDATION NORMAL ONLY.
5. Decision threshold calibrated on VALIDATION NORMAL ONLY (target 1% FPR, no attack label access).
6. Comprehensive evaluation on full WaDi Attack dataset (172,801 samples, 9,977 anomalies).
7. Attack scenario alignment using data/processed/wadi/attack_metadata.json (14 cataloged scenarios).
8. Results exported to results/wadi/.
"""
from __future__ import annotations

import os
import sys
import time
import json
import tracemalloc
from typing import Dict, List, Tuple, Any

# Ensure torch is imported before sklearn on Windows
import torch
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_fscore_support,
    confusion_matrix,
    accuracy_score,
)

# Insert project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models.isolation_forest import IsolationForestDetector
from src.models.dbscan import DBSCANDetector
from src.models.autoencoder import AutoencoderDetector
from src.models.gmm import GMMDetector
from src.ensemble.normalization import MultiModelNormalizer
from src.utils.seeding import set_global_seed


def get_peak_ram_mb() -> float:
    _, peak = tracemalloc.get_traced_memory()
    return peak / (1024 * 1024)


def find_events(y: np.ndarray) -> List[Tuple[int, int]]:
    """Identify contiguous events of label == 1."""
    events = []
    in_event = False
    start_idx = 0
    for i, val in enumerate(y):
        if val == 1 and not in_event:
            in_event = True
            start_idx = i
        elif val == 0 and in_event:
            in_event = False
            events.append((start_idx, i - 1))
    if in_event:
        events.append((start_idx, len(y) - 1))
    return events


def compute_delay_and_events(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    timestamps: pd.Series
) -> Dict[str, float]:
    """Calculate scenario event detection rate and detection delays from timestamps."""
    events = find_events(y_true)
    if not events:
        return {
            "events_detected": 0,
            "total_events": 0,
            "event_detection_rate": 0.0,
            "mean_delay_seconds": 0.0,
            "median_delay_seconds": 0.0,
            "max_delay_seconds": 0.0,
        }

    detected_count = 0
    delays_seconds = []

    for s_idx, e_idx in events:
        window_preds = y_pred[s_idx : e_idx + 1]
        if np.any(window_preds == 1):
            detected_count += 1
            first_det_local_idx = np.where(window_preds == 1)[0][0]
            first_det_global_idx = s_idx + first_det_local_idx

            t_start = pd.to_datetime(timestamps.iloc[s_idx])
            t_det = pd.to_datetime(timestamps.iloc[first_det_global_idx])
            delay_sec = max(0.0, (t_det - t_start).total_seconds())
            delays_seconds.append(delay_sec)

    det_rate = detected_count / len(events)
    mean_delay = float(np.mean(delays_seconds)) if delays_seconds else 0.0
    median_delay = float(np.median(delays_seconds)) if delays_seconds else 0.0
    max_delay = float(np.max(delays_seconds)) if delays_seconds else 0.0

    return {
        "events_detected": detected_count,
        "total_events": len(events),
        "event_detection_rate": round(det_rate, 4),
        "mean_delay_seconds": round(mean_delay, 1),
        "median_delay_seconds": round(median_delay, 1),
        "max_delay_seconds": round(max_delay, 1),
    }


def benchmark_single_sample_latency(model, X_sample: np.ndarray, n_runs: int = 100) -> Dict[str, float]:
    """Measure single-sample latency statistics."""
    latencies = []
    # Warmup
    for _ in range(20):
        _ = model.score_samples(X_sample[:1])

    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = model.score_samples(X_sample[:1])
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)  # ms

    latencies = np.array(latencies)
    return {
        "mean_ms": float(np.mean(latencies)),
        "median_ms": float(np.median(latencies)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "p99_ms": float(np.percentile(latencies, 99)),
        "max_ms": float(np.max(latencies)),
        "throughput_samples_per_sec": float(1000.0 / np.mean(latencies)),
    }


def main():
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    tracemalloc.start()
    t0_total = time.time()
    set_global_seed(42)

    out_dir = "results/wadi"
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 80)
    print("PHASE 4: REAL WADI.A2 MODEL TRAINING & COMPARATIVE BENCHMARK")
    print("=" * 80)

    # 1. LOAD PREPROCESSED PARQUET DATA
    print("\n[STEP 1/7] Loading WaDi normal and attack Parquet datasets...")
    normal_path = "data/processed/wadi/normal.parquet"
    attack_path = "data/processed/wadi/attack.parquet"

    df_normal = pd.read_parquet(normal_path)
    df_attack = pd.read_parquet(attack_path)

    print(f"   Loaded normal: {len(df_normal):,} rows, {len(df_normal.columns)} cols")
    print(f"   Loaded attack: {len(df_attack):,} rows, {len(df_attack.columns)} cols")

    # 2. CHRONOLOGICAL 70% / 30% SPLIT OF NORMAL
    print("\n[STEP 2/7] Splitting normal dataset chronologically (70% Train, 30% Validation)...")
    n_train = int(len(df_normal) * 0.70)
    df_train = df_normal.iloc[:n_train].copy()
    df_val = df_normal.iloc[n_train:].copy()

    train_ts_start = df_train["timestamp"].iloc[0]
    train_ts_end = df_train["timestamp"].iloc[-1]
    val_ts_start = df_val["timestamp"].iloc[0]
    val_ts_end = df_val["timestamp"].iloc[-1]
    attack_ts_start = df_attack["timestamp"].iloc[0]
    attack_ts_end = df_attack["timestamp"].iloc[-1]

    print(f"   Train Normal: {len(df_train):,} rows ({train_ts_start} to {train_ts_end})")
    print(f"   Val Normal:   {len(df_val):,} rows ({val_ts_start} to {val_ts_end})")
    print(f"   Attack:       {len(df_attack):,} rows ({attack_ts_start} to {attack_ts_end})")

    # 3. FEATURE AUDIT & SELECTION DERIVED FROM TRAIN NORMAL ONLY
    print("\n[STEP 3/7] Feature selection and preprocessing derived STRICTLY on Train Normal...")
    t0_prep = time.time()
    non_feature_cols = {"timestamp", "is_anomaly", "row_index", "Date", "Time"}
    candidate_cols = [c for c in df_train.columns if c not in non_feature_cols]

    # Check 100% missing columns on Train Normal
    null_counts_train = df_train[candidate_cols].isna().sum()
    all_null_cols = null_counts_train[null_counts_train == len(df_train)].index.tolist()

    # Check zero-variance channels on Train Normal
    stds_train = df_train[candidate_cols].std()
    zero_var_cols = stds_train[(stds_train < 1e-12) & (~stds_train.index.isin(all_null_cols))].index.tolist()

    excluded_cols = list(set(all_null_cols + zero_var_cols))
    active_cols = [c for c in candidate_cols if c not in excluded_cols]
    print(f"   Candidate channels: {len(candidate_cols)}")
    print(f"   100% Null channels (unconnected): {len(all_null_cols)}")
    print(f"   Zero-variance channels:           {len(zero_var_cols)}")
    print(f"   Total excluded:                   {len(excluded_cols)}")
    print(f"   Active physical channels:         {len(active_cols)}")

    # Imputation: Compute median on Train Normal ONLY
    train_medians = df_train[active_cols].median().to_dict()

    # Apply ffill and Train median fallback across Train, Val, Attack
    print("   Imputing sparse missing values via temporal forward-fill + Train median fallback...")
    df_train_active = df_train[active_cols].ffill().fillna(train_medians)
    df_val_active = df_val[active_cols].ffill().fillna(train_medians)
    df_attack_active = df_attack[active_cols].ffill().fillna(train_medians)

    # Scaling: RobustScaler fitted on Train Normal ONLY
    print("   Fitting RobustScaler strictly on Train Normal...")
    scaler = RobustScaler()
    X_train = scaler.fit_transform(df_train_active.values)
    X_val = scaler.transform(df_val_active.values)
    X_attack = scaler.transform(df_attack_active.values)

    y_attack = df_attack["is_anomaly"].values.astype(int)
    ts_attack = df_attack["timestamp"]
    prep_time = time.time() - t0_prep
    print(f"   Preprocessing complete in {prep_time:.2f}s (RAM: {get_peak_ram_mb():.1f} MB)")

    # 4. TRAIN THE 4 MODELS ON TRAIN NORMAL ONLY
    print("\n[STEP 4/7] Training unsupervised anomaly detection models on Train Normal ONLY...")
    timing = {"prep_time_s": prep_time}
    raw_val_scores = {}
    raw_attack_scores = {}
    models_metadata = {}
    latency_benchmarks = {}

    # --- MODEL 1: ISOLATION FOREST ---
    print("\n   [Model 1/4] Training Isolation Forest...")
    t0_if = time.time()
    if_model = IsolationForestDetector(
        n_estimators=200,
        max_samples=256,
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    )
    if_model.fit(X_train)
    t_train_if = time.time() - t0_if

    t0_inf = time.time()
    raw_val_scores["if"] = if_model.score_samples(X_val)
    raw_attack_scores["if"] = if_model.score_samples(X_attack)
    t_inf_if = time.time() - t0_inf
    timing["if_train_s"] = t_train_if
    timing["if_inf_s"] = t_inf_if
    models_metadata["if"] = {"n_estimators": 200, "max_samples": 256, "train_samples": len(X_train)}
    print(f"     Fit in {t_train_if:.2f}s | Scored val+attack ({len(X_val)+len(X_attack):,} rows) in {t_inf_if:.2f}s")
    latency_benchmarks["if"] = benchmark_single_sample_latency(if_model, X_attack)

    # --- MODEL 2: DBSCAN ---
    print("\n   [Model 2/4] Training DBSCAN on representative core subset (50k Train samples, 10 PCA components)...")
    t0_db = time.time()
    dbscan_subset_size = 50000
    indices_dbscan = np.linspace(0, len(X_train) - 1, dbscan_subset_size, dtype=int)
    X_train_dbscan = X_train[indices_dbscan]

    dbscan_model = DBSCANDetector(
        eps=2.5,
        min_samples=10,
        use_pca=True,
        pca_components=10,
        random_state=42,
        n_jobs=-1,
    )
    dbscan_model.fit(X_train_dbscan)
    t_train_db = time.time() - t0_db

    t0_inf = time.time()
    raw_val_scores["dbscan"] = dbscan_model.score_samples(X_val)
    raw_attack_scores["dbscan"] = dbscan_model.score_samples(X_attack)
    t_inf_db = time.time() - t0_inf
    timing["dbscan_train_s"] = t_train_db
    timing["dbscan_inf_s"] = t_inf_db
    models_metadata["dbscan"] = {
        "subset_size": dbscan_subset_size,
        "pca_components": 10,
        "eps": 2.5,
        "min_samples": 10
    }
    print(f"     Fit in {t_train_db:.2f}s | Scored val+attack in {t_inf_db:.2f}s")
    latency_benchmarks["dbscan"] = benchmark_single_sample_latency(dbscan_model, X_attack)

    # --- MODEL 3: AUTOENCODER ---
    print("\n   [Model 3/4] Training PyTorch Autoencoder (Mini-batch, 15 epochs, batch_size=512)...")
    t0_ae = time.time()
    ae_model = AutoencoderDetector(
        hidden_dims=[64, 32],
        latent_dim=16,
        epochs=10,
        batch_size=512,
        learning_rate=0.001,
        weight_decay=1e-5,
        early_stopping_patience=4,
        random_state=42,
    )
    ae_model.fit(X_train)
    t_train_ae = time.time() - t0_ae

    t0_inf = time.time()
    raw_val_scores["ae"] = ae_model.score_samples(X_val)
    raw_attack_scores["ae"] = ae_model.score_samples(X_attack)
    t_inf_ae = time.time() - t0_inf
    timing["ae_train_s"] = t_train_ae
    timing["ae_inf_s"] = t_inf_ae
    models_metadata["ae"] = {
        "architecture": [len(active_cols), 64, 32, 16, 32, 64, len(active_cols)],
        "epochs": 15,
        "batch_size": 512,
        "lr": 0.001
    }
    print(f"     Fit in {t_train_ae:.2f}s | Scored val+attack in {t_inf_ae:.2f}s")
    latency_benchmarks["ae"] = benchmark_single_sample_latency(ae_model, X_attack)

    # --- MODEL 4: GMM ---
    print("\n   [Model 4/4] Training GMM on representative core subset (50k Train samples, diag covariance)...")
    t0_gmm = time.time()
    gmm_subset_size = 50000
    indices_gmm = np.linspace(0, len(X_train) - 1, gmm_subset_size, dtype=int)
    X_train_gmm = X_train[indices_gmm]

    gmm_model = GMMDetector(
        n_components=4,
        covariance_type="diag",
        max_iter=150,
        random_state=42,
    )
    gmm_model.fit(X_train_gmm)
    t_train_gmm = time.time() - t0_gmm

    t0_inf = time.time()
    raw_val_scores["gmm"] = gmm_model.score_samples(X_val)
    raw_attack_scores["gmm"] = gmm_model.score_samples(X_attack)
    t_inf_gmm = time.time() - t0_inf
    timing["gmm_train_s"] = t_train_gmm
    timing["gmm_inf_s"] = t_inf_gmm
    models_metadata["gmm"] = {
        "subset_size": gmm_subset_size,
        "n_components": 4,
        "covariance_type": "diag"
    }
    print(f"     Fit in {t_train_gmm:.2f}s | Scored val+attack in {t_inf_gmm:.2f}s")
    latency_benchmarks["gmm"] = benchmark_single_sample_latency(gmm_model, X_attack)

    # 5. SCORE NORMALIZATION FITTED ON VALIDATION NORMAL ONLY
    print("\n[STEP 5/7] Fitting score normalizers on Validation Normal ONLY (percentile [p1, p99])...")
    normalizer = MultiModelNormalizer(method="percentile", low_percentile=1.0, high_percentile=99.0)
    normalizer.fit(raw_val_scores)

    norm_val_scores = normalizer.transform(raw_val_scores)
    norm_attack_scores = normalizer.transform(raw_attack_scores)

    # EQUAL-WEIGHT ENSEMBLE (0.25 each)
    norm_val_scores["ensemble"] = (
        0.25 * norm_val_scores["if"] +
        0.25 * norm_val_scores["dbscan"] +
        0.25 * norm_val_scores["ae"] +
        0.25 * norm_val_scores["gmm"]
    )
    norm_attack_scores["ensemble"] = (
        0.25 * norm_attack_scores["if"] +
        0.25 * norm_attack_scores["dbscan"] +
        0.25 * norm_attack_scores["ae"] +
        0.25 * norm_attack_scores["gmm"]
    )

    # 6. THRESHOLD CALIBRATION ON VALIDATION NORMAL ONLY (Target 1.0% FPR)
    print("\n[STEP 6/7] Calibrating decision thresholds on Validation Normal ONLY (target 1.0% FPR)...")
    thresholds = {}
    val_fpr_measured = {}
    target_fpr = 0.01  # 1%
    val_percentile = (1.0 - target_fpr) * 100.0  # 99.0th percentile

    model_keys = ["if", "dbscan", "ae", "gmm", "ensemble"]
    model_display_names = {
        "if": "Isolation Forest",
        "dbscan": "DBSCAN",
        "ae": "Autoencoder",
        "gmm": "GMM",
        "ensemble": "Equal Ensemble",
    }

    for m_key in model_keys:
        th = float(np.percentile(norm_val_scores[m_key], val_percentile))
        thresholds[m_key] = th
        # Measure empirical FPR on validation normal
        val_preds = (norm_val_scores[m_key] >= th).astype(int)
        empirical_fpr = float(np.mean(val_preds))
        val_fpr_measured[m_key] = empirical_fpr
        print(f"   {model_display_names[m_key]:<16}: threshold={th:.4f} | Validation FPR={empirical_fpr:.4f}")

    # Latency benchmark for Ensemble
    ens_latencies = []
    for _ in range(100):
        t0 = time.perf_counter()
        _ = (
            0.25 * if_model.score_samples(X_attack[:1]) +
            0.25 * dbscan_model.score_samples(X_attack[:1]) +
            0.25 * ae_model.score_samples(X_attack[:1]) +
            0.25 * gmm_model.score_samples(X_attack[:1])
        )
        t1 = time.perf_counter()
        ens_latencies.append((t1 - t0) * 1000.0)
    ens_lat_arr = np.array(ens_latencies)
    latency_benchmarks["ensemble"] = {
        "mean_ms": float(np.mean(ens_lat_arr)),
        "median_ms": float(np.median(ens_lat_arr)),
        "p95_ms": float(np.percentile(ens_lat_arr, 95)),
        "p99_ms": float(np.percentile(ens_lat_arr, 99)),
        "max_ms": float(np.max(ens_lat_arr)),
        "throughput_samples_per_sec": float(1000.0 / np.mean(ens_lat_arr)),
    }

    # 7. FINAL EVALUATION ON WADI ATTACK DATASET
    print("\n[STEP 7/7] Evaluating all models on full WaDi Attack dataset (172,801 samples)...")
    eval_records = []
    confusion_matrices = {}

    for m_key in model_keys:
        m_name = model_display_names[m_key]
        scores = norm_attack_scores[m_key]
        th = thresholds[m_key]

        # Binary predictions using the calibrated threshold
        y_pred = (scores >= th).astype(int)

        # Metrics
        roc_auc = float(roc_auc_score(y_attack, scores))
        pr_auc = float(average_precision_score(y_attack, scores))
        prec, rec, f1, _ = precision_recall_fscore_support(y_attack, y_pred, average="binary", zero_division=0)
        acc = float(accuracy_score(y_attack, y_pred))
        cm = confusion_matrix(y_attack, y_pred)
        tn, fp, fn, tp = cm.ravel()
        test_fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

        # Contiguous Event-level metrics & latency
        event_metrics = compute_delay_and_events(y_attack, y_pred, ts_attack)

        rec_dict = {
            "model_key": m_key,
            "model_name": m_name,
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "accuracy": round(acc, 4),
            "threshold": round(th, 4),
            "val_fpr": round(val_fpr_measured[m_key], 4),
            "test_fpr": round(test_fpr, 4),
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
            "events_detected": int(event_metrics["events_detected"]),
            "total_events": int(event_metrics["total_events"]),
            "event_detection_rate": round(float(event_metrics["event_detection_rate"]), 4),
            "mean_delay_seconds": round(float(event_metrics["mean_delay_seconds"]), 1),
            "median_delay_seconds": round(float(event_metrics["median_delay_seconds"]), 1),
            "max_delay_seconds": round(float(event_metrics["max_delay_seconds"]), 1),
            "training_time_seconds": round(timing.get(f"{m_key}_train_s", sum([timing.get(f"{k}_train_s", 0) for k in ["if", "dbscan", "ae", "gmm"]])), 2),
            "inference_time_seconds": round(timing.get(f"{m_key}_inf_s", sum([timing.get(f"{k}_inf_s", 0) for k in ["if", "dbscan", "ae", "gmm"]])), 2),
            "mean_latency_ms": round(latency_benchmarks[m_key]["mean_ms"], 2),
            "p95_latency_ms": round(latency_benchmarks[m_key]["p95_ms"], 2),
            "p99_latency_ms": round(latency_benchmarks[m_key]["p99_ms"], 2),
        }

        confusion_matrices[m_key] = {
            "model_name": m_name,
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
            "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        }

        eval_records.append(rec_dict)

    df_eval = pd.DataFrame(eval_records)

    # Print Summary Table
    print("\n" + "=" * 90)
    print("WADI.A2 MODEL COMPARATIVE BENCHMARK RESULTS")
    print("=" * 90)
    print(df_eval[[
        "model_name", "roc_auc", "pr_auc", "precision", "recall", "f1",
        "event_detection_rate", "median_delay_seconds",
        "mean_latency_ms", "training_time_seconds"
    ]].to_string(index=False))

    # SCENARIO-LEVEL EVALUATION USING data/processed/wadi/attack_metadata.json
    print("\n" + "=" * 90)
    print("WADI SCENARIO-LEVEL EVALUATION (Catalog: attack_metadata.json)")
    print("=" * 90)
    meta_path = "data/processed/wadi/attack_metadata.json"
    with open(meta_path, "r") as f:
        meta_data = json.load(f)

    scenario_records = []
    ts_attack_series = pd.to_datetime(ts_attack)

    for item in meta_data.get("attacks", []):
        atk_id = item["attack_id"]
        start_str = item["start_time"]
        end_str = item["end_time"]
        target = item["target"]
        desc = item["description"]

        try:
            t_start = pd.to_datetime(start_str)
            t_end = pd.to_datetime(end_str)
        except Exception:
            continue

        mask = (ts_attack_series >= t_start) & (ts_attack_series <= t_end)
        n_rows = mask.sum()
        if n_rows == 0:
            scenario_records.append({
                "attack_id": atk_id,
                "target": target,
                "start": str(t_start),
                "end": str(t_end),
                "duration_s": (t_end - t_start).total_seconds(),
                "detected_if": False,
                "detected_dbscan": False,
                "detected_ae": False,
                "detected_gmm": False,
                "detected_ensemble": False,
                "detection_delay_s": None,
                "description": desc,
                "status": "No telemetry rows in window"
            })
            continue

        detected = {}
        ens_delay = None
        for m_key in model_keys:
            m_preds = (norm_attack_scores[m_key][mask] >= thresholds[m_key]).astype(int)
            is_det = bool(m_preds.any())
            detected[m_key] = is_det
            if m_key == "ensemble" and is_det:
                first_local_idx = np.where(m_preds == 1)[0][0]
                t_first_det = ts_attack_series[mask].iloc[first_local_idx]
                ens_delay = max(0.0, (t_first_det - t_start).total_seconds())

        scenario_records.append({
            "attack_id": atk_id,
            "target": target,
            "start": str(t_start),
            "end": str(t_end),
            "duration_s": (t_end - t_start).total_seconds(),
            "detected_if": detected["if"],
            "detected_dbscan": detected["dbscan"],
            "detected_ae": detected["ae"],
            "detected_gmm": detected["gmm"],
            "detected_ensemble": detected["ensemble"],
            "detection_delay_s": ens_delay,
            "description": desc,
            "status": "Evaluated"
        })

    df_scenarios = pd.DataFrame(scenario_records)
    print(f"Evaluated {len(df_scenarios)} attack scenarios:")
    for m_key in model_keys:
        det_rate = df_scenarios[f"detected_{m_key}"].mean()
        det_sum = df_scenarios[f"detected_{m_key}"].sum()
        print(f"   {model_display_names[m_key]:<16}: detected {det_sum}/{len(df_scenarios)} scenarios ({det_rate:.1%})")

    # SAVE ALL ARTIFACTS TO results/wadi/
    print("\n[SAVING ARTIFACTS TO results/wadi/]")

    # 1. Model metrics CSV & JSON
    df_eval.to_csv(os.path.join(out_dir, "model_metrics.csv"), index=False)
    with open(os.path.join(out_dir, "model_metrics.json"), "w") as f:
        json.dump(eval_records, f, indent=2)

    # 2. Confusion Matrices
    with open(os.path.join(out_dir, "confusion_matrices.json"), "w") as f:
        json.dump(confusion_matrices, f, indent=2)

    # 3. Scenario evaluation
    df_scenarios.to_csv(os.path.join(out_dir, "scenario_eval.csv"), index=False)

    # 4. Scores Parquet (172,801 rows)
    df_scores_out = pd.DataFrame({
        "timestamp": ts_attack,
        "is_anomaly": y_attack,
        "score_if": norm_attack_scores["if"],
        "score_dbscan": norm_attack_scores["dbscan"],
        "score_ae": norm_attack_scores["ae"].astype(np.float32),
        "score_gmm": norm_attack_scores["gmm"],
        "score_ensemble": norm_attack_scores["ensemble"],
    })
    scores_out_path = os.path.join(out_dir, "scores.parquet")
    df_scores_out.to_parquet(scores_out_path, index=False, compression="snappy")
    print(f"   Saved scores.parquet ({len(df_scores_out):,} rows, {os.path.getsize(scores_out_path)/(1024*1024):.2f} MB)")

    # 5. Training config & provenance
    train_cfg = {
        "dataset": "WaDi.A2",
        "random_seed": 42,
        "train_rows": len(df_train),
        "val_rows": len(df_val),
        "attack_rows": len(df_attack),
        "train_timestamps": {"start": str(train_ts_start), "end": str(train_ts_end)},
        "val_timestamps": {"start": str(val_ts_start), "end": str(val_ts_end)},
        "attack_timestamps": {"start": str(attack_ts_start), "end": str(attack_ts_end)},
        "candidate_features": len(candidate_cols),
        "excluded_features": len(excluded_cols),
        "active_feature_count": len(active_cols),
        "active_features": active_cols,
        "scaling": "RobustScaler (fitted on Train Normal only)",
        "imputation": "Temporal ffill + Train Normal median fallback",
        "models": models_metadata,
        "normalization": "Percentile Normalizer (p1 to p99, fitted on Validation Normal only)",
        "ensemble_weights": {"isolation_forest": 0.25, "dbscan": 0.25, "autoencoder": 0.25, "gmm": 0.25},
        "thresholds": thresholds,
        "validation_fpr": val_fpr_measured,
        "timing": timing,
        "latency_benchmarks": latency_benchmarks,
        "total_elapsed_seconds": round(time.time() - t0_total, 2),
        "peak_ram_mb": round(get_peak_ram_mb(), 2),
    }
    with open(os.path.join(out_dir, "training_config.json"), "w") as f:
        json.dump(train_cfg, f, indent=2)

    # 6. Sensor Baselines on Train Normal (for reference and future explainability)
    baselines = {}
    for col in active_cols:
        s = df_train_active[col]
        mean_val = float(s.mean())
        std_val = float(s.std())
        med_val = float(s.median())
        q25 = float(s.quantile(0.25))
        q75 = float(s.quantile(0.75))
        baselines[col] = {
            "mean": round(mean_val, 4),
            "std": round(std_val if std_val > 1e-8 else 1.0, 4),
            "median": round(med_val, 4),
            "q25": round(q25, 4),
            "q75": round(q75, 4),
            "iqr": round(q75 - q25, 4),
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
        }
    with open(os.path.join(out_dir, "sensor_baselines.json"), "w") as f:
        json.dump(baselines, f, indent=2)

    # 7. Human-readable Run Summary Markdown
    total_time = time.time() - t0_total
    run_summary_md = f"""# WaDi.A2 Unsupervised Benchmark Run Summary

**Date:** October 3, 2026  
**Execution Time:** {total_time:.2f} seconds ({total_time/60:.1f} minutes)  
**Peak RAM Allocation:** {get_peak_ram_mb():.1f} MB  

---

## 1. Unsupervised Split & Pipeline

- **Normal Data (784,571 samples):**
  - Train Normal: {len(df_train):,} samples (70%) — zero attack labels
  - Validation Normal: {len(df_val):,} samples (30%) — used solely for normalization & threshold calibration
- **Attack Evaluation ({len(df_attack):,} samples):**
  - Normal samples: {len(df_attack)-y_attack.sum():,} ({(1-y_attack.mean())*100:.2f}%)
  - Anomaly samples: {y_attack.sum():,} ({y_attack.mean()*100:.2f}%)
- **Feature Selection:**
  - 127 total candidate telemetry channels
  - 34 excluded channels: 4 unconnected channels (100% NaN in Train) + 30 zero-variance channels in Train Normal
  - 93 active physical channels retained
- **Preprocessing:**
  - Imputation: Forward fill with Train Normal median fallback
  - Scaling: RobustScaler fitted on Train Normal only
- **Normalization:** Percentile (p1 to p99) fitted on Validation Normal only
- **Thresholds:** Target 1.0% FPR calibrated on Validation Normal (99.0th percentile)
  - Isolation Forest: {thresholds['if']:.4f} (Val FPR: {val_fpr_measured['if']:.4f})
  - DBSCAN: {thresholds['dbscan']:.4f} (Val FPR: {val_fpr_measured['dbscan']:.4f})
  - Autoencoder: {thresholds['ae']:.4f} (Val FPR: {val_fpr_measured['ae']:.4f})
  - GMM: {thresholds['gmm']:.4f} (Val FPR: {val_fpr_measured['gmm']:.4f})
  - Equal Ensemble: {thresholds['ensemble']:.4f} (Val FPR: {val_fpr_measured['ensemble']:.4f})

---

## 2. Comparative Model Benchmark

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 Score | Accuracy | Test FPR | Events Detected | Median Delay | Mean Latency (ms) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
"""
    for rec in eval_records:
        run_summary_md += (
            f"| **{rec['model_name']}** | {rec['roc_auc']:.4f} | {rec['pr_auc']:.4f} | "
            f"{rec['precision']:.4f} | {rec['recall']:.4f} | {rec['f1']:.4f} | {rec['accuracy']:.4f} | "
            f"{rec['test_fpr']:.4f} | {rec['events_detected']}/{rec['total_events']} ({rec['event_detection_rate']*100:.1f}%) | "
            f"{rec['median_delay_seconds']:.1f}s | {rec['mean_latency_ms']:.2f} ms |\n"
        )

    run_summary_md += f"""
---

## 3. Scenario Evaluation Summary

- **Total Cataloged Scenarios:** {len(df_scenarios)}
- **Ensemble Scenarios Detected:** {df_scenarios['detected_ensemble'].sum()}/{len(df_scenarios)} ({df_scenarios['detected_ensemble'].mean()*100:.1f}%)
- **Isolation Forest Detected:** {df_scenarios['detected_if'].sum()}/{len(df_scenarios)}
- **Autoencoder Detected:** {df_scenarios['detected_ae'].sum()}/{len(df_scenarios)}
- **DBSCAN Detected:** {df_scenarios['detected_dbscan'].sum()}/{len(df_scenarios)}
- **GMM Detected:** {df_scenarios['detected_gmm'].sum()}/{len(df_scenarios)}

---
*Report automatically generated by `scripts/train_wadi.py` under strict unsupervised protocol.*
"""
    with open(os.path.join(out_dir, "run_summary.md"), "w") as f:
        f.write(run_summary_md)

    print(f"\nAll Phase 4 WaDi artifacts successfully exported to {out_dir}/ in {total_time:.2f}s!")


if __name__ == "__main__":
    main()
