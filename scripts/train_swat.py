"""PHASE 2 — SWaT Model Training & Comparative Evaluation Pipeline.

Strictly adheres to unsupervised training discipline:
1. Chronological split of SWaT normal dataset: 70% Train, 30% Validation.
2. Preprocessing (zero-variance drop, scaling) fitted on TRAIN NORMAL ONLY.
3. Models fitted on TRAIN NORMAL ONLY (subsamples for DBSCAN and GMM from Train Normal).
4. Score normalizers fitted on VALIDATION NORMAL ONLY.
5. Decision threshold calibrated on VALIDATION NORMAL ONLY (no attack label access).
6. Comprehensive evaluation on full SWaT Attack dataset (449,919 samples).
7. Attack scenario alignment using attack_metadata.json (35 continuous periods / 41 scenarios).
8. Results exported to results/swat/.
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

from src.data.loaders.swat_loader import SWaTLoader
from src.data.validation.schema import assert_no_label_leakage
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
    true_events = find_events(y_true)
    if not true_events:
        return {"detected_events": 0, "total_events": 0, "event_detection_rate": 0.0,
                "mean_delay_s": 0.0, "median_delay_s": 0.0, "max_delay_s": 0.0}

    detected_count = 0
    delays_seconds = []

    for s, e in true_events:
        # Check if there is any prediction within the event window
        event_preds = np.where(y_pred[s:e+1] == 1)[0]
        if len(event_preds) > 0:
            detected_count += 1
            first_pred_idx = s + event_preds[0]
            delay_s = (timestamps.iloc[first_pred_idx] - timestamps.iloc[s]).total_seconds()
            delays_seconds.append(max(0.0, delay_s))

    event_rate = detected_count / len(true_events) if true_events else 0.0
    mean_delay = float(np.mean(delays_seconds)) if delays_seconds else 0.0
    median_delay = float(np.median(delays_seconds)) if delays_seconds else 0.0
    max_delay = float(np.max(delays_seconds)) if delays_seconds else 0.0

    return {
        "detected_events": detected_count,
        "total_events": len(true_events),
        "event_detection_rate": event_rate,
        "mean_delay_s": mean_delay,
        "median_delay_s": median_delay,
        "max_delay_s": max_delay
    }


def main():
    tracemalloc.start()
    t_start_total = time.time()
    set_global_seed(42)

    out_dir = "results/swat"
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 70)
    print("PHASE 2 — REAL SWAT MODEL TRAINING & COMPARATIVE EVALUATION")
    print("=" * 70)

    # 1. LOAD DATA
    print("\n[STEP 1/7] Loading processed SWaT Parquet datasets...")
    loader = SWaTLoader()
    ds_normal = loader.load(split="normal")
    ds_attack = loader.load(split="attack")

    df_normal = ds_normal.df
    df_attack = ds_attack.df

    print(f"   SWaT Normal loaded: {len(df_normal):,} rows, {df_normal.shape[1]} columns")
    print(f"   SWaT Attack loaded: {len(df_attack):,} rows, {df_attack.shape[1]} columns")

    # 2. CHRONOLOGICAL SPLIT
    print("\n[STEP 2/7] Splitting SWaT Normal chronologically (70% Train, 30% Validation)...")
    n_total_normal = len(df_normal)
    n_train = int(n_total_normal * 0.70)
    n_val = n_total_normal - n_train

    df_train = df_normal.iloc[:n_train].copy().reset_index(drop=True)
    df_val = df_normal.iloc[n_train:].copy().reset_index(drop=True)

    train_ts_start = df_train["timestamp"].iloc[0]
    train_ts_end = df_train["timestamp"].iloc[-1]
    train_duration = train_ts_end - train_ts_start

    val_ts_start = df_val["timestamp"].iloc[0]
    val_ts_end = df_val["timestamp"].iloc[-1]
    val_duration = val_ts_end - val_ts_start

    attack_ts_start = df_attack["timestamp"].iloc[0]
    attack_ts_end = df_attack["timestamp"].iloc[-1]
    attack_duration = attack_ts_end - attack_ts_start

    print(f"   Train Normal:      {len(df_train):,} rows ({len(df_train)/n_total_normal:.1%}) | {train_ts_start} -> {train_ts_end} ({train_duration})")
    print(f"   Validation Normal: {len(df_val):,} rows ({len(df_val)/n_total_normal:.1%}) | {val_ts_start} -> {val_ts_end} ({val_duration})")
    print(f"   Attack Evaluation: {len(df_attack):,} rows | {attack_ts_start} -> {attack_ts_end} ({attack_duration})")

    # 3. PREPROCESSING (FIT ON TRAIN ONLY)
    print("\n[STEP 3/7] Feature selection and preprocessing (Fitted on Train Normal ONLY)...")
    t0_prep = time.time()
    raw_feature_cols = [c for c in df_train.columns if c not in ["timestamp", "is_anomaly"]]
    assert len(raw_feature_cols) == 51, f"Expected 51 raw features, found {len(raw_feature_cols)}"

    # Identify zero-variance features on Train Normal ONLY
    train_stds = df_train[raw_feature_cols].std()
    zero_var_cols = train_stds[train_stds < 1e-6].index.tolist()
    active_feature_cols = [c for c in raw_feature_cols if c not in zero_var_cols]

    print(f"   Original features:         {len(raw_feature_cols)}")
    print(f"   Zero-variance cols (Train): {len(zero_var_cols)}: {zero_var_cols}")
    print(f"   Final active features:      {len(active_feature_cols)}")

    # Strict leakage assertion
    assert_no_label_leakage(active_feature_cols)

    # Fit RobustScaler on Train Normal ONLY
    scaler = RobustScaler()
    X_train = scaler.fit_transform(df_train[active_feature_cols].values)
    X_val = scaler.transform(df_val[active_feature_cols].values)
    X_attack = scaler.transform(df_attack[active_feature_cols].values)

    y_attack = df_attack["is_anomaly"].values.astype(int)
    ts_attack = df_attack["timestamp"]
    prep_time = time.time() - t0_prep
    print(f"   Preprocessing completed in {prep_time:.2f}s (RAM: {get_peak_ram_mb():.1f} MB)")

    # 4. TRAIN MODELS ON TRAIN NORMAL ONLY
    print("\n[STEP 4/7] Training anomaly detection models on Train Normal ONLY...")
    timing = {"prep_time_s": prep_time}
    raw_val_scores = {}
    raw_attack_scores = {}
    models_metadata = {}

    # --- MODEL 1: ISOLATION FOREST ---
    print("\n   [Model 1/4] Training Isolation Forest...")
    t0_if = time.time()
    if_model = IsolationForestDetector(
        n_estimators=200,
        max_samples="auto",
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
    models_metadata["if"] = {"n_estimators": 200, "max_samples": "auto", "train_samples": len(X_train)}
    print(f"     Fit in {t_train_if:.2f}s | Scored val+attack ({len(X_val)+len(X_attack):,} rows) in {t_inf_if:.2f}s")

    # --- MODEL 2: DBSCAN ---
    print("\n   [Model 2/4] Training DBSCAN on representative core subset (50k Train samples)...")
    t0_db = time.time()
    dbscan_subset_size = 50000
    X_train_dbscan = X_train[:dbscan_subset_size]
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
    models_metadata["dbscan"] = {"subset_size": dbscan_subset_size, "pca_components": 10, "eps": 2.5, "min_samples": 10}
    print(f"     Fit in {t_train_db:.2f}s | Scored val+attack in {t_inf_db:.2f}s")

    # --- MODEL 3: AUTOENCODER ---
    print("\n   [Model 3/4] Training PyTorch Deep Autoencoder (Mini-batch, 20 epochs)...")
    t0_ae = time.time()
    ae_model = AutoencoderDetector(
        hidden_dims=[64, 32],
        latent_dim=16,
        epochs=20,
        batch_size=512,
        learning_rate=0.001,
        weight_decay=1e-5,
        early_stopping_patience=5,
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
    models_metadata["ae"] = {"architecture": [len(active_feature_cols), 64, 32, 16, 32, 64, len(active_feature_cols)],
                             "epochs": 20, "batch_size": 512, "lr": 0.001}
    print(f"     Fit in {t_train_ae:.2f}s | Scored val+attack in {t_inf_ae:.2f}s")

    # --- MODEL 4: GMM ---
    print("\n   [Model 4/4] Training Gaussian Mixture Model (50k Train samples, diag covariance)...")
    t0_gmm = time.time()
    gmm_subset_size = 50000
    X_train_gmm = X_train[:gmm_subset_size]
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
    models_metadata["gmm"] = {"subset_size": gmm_subset_size, "n_components": 4, "covariance_type": "diag"}
    print(f"     Fit in {t_train_gmm:.2f}s | Scored val+attack in {t_inf_gmm:.2f}s")

    # 5. SCORE NORMALIZATION (FITTED ON VALIDATION NORMAL ONLY)
    print("\n[STEP 5/7] Fitting score normalizers on VALIDATION NORMAL ONLY...")
    normalizer = MultiModelNormalizer(method="percentile", low_percentile=1.0, high_percentile=99.0)
    normalizer.fit(raw_val_scores)

    norm_val_scores = normalizer.transform(raw_val_scores)
    norm_attack_scores = normalizer.transform(raw_attack_scores)

    # 6. EQUAL-WEIGHT ENSEMBLE (0.25 EACH)
    print("\n[STEP 6/7] Computing Equal-Weight Ensemble (0.25 * IF + 0.25 * DBSCAN + 0.25 * AE + 0.25 * GMM)...")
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

    # 7. THRESHOLD CALIBRATION (CALIBRATED ON VALIDATION NORMAL ONLY)
    print("\n[STEP 7/7] Calibrating decision thresholds on VALIDATION NORMAL ONLY (Target 1.0% FPR = p99)...")
    thresholds = {}
    val_fprs = {}
    for name in ["if", "dbscan", "ae", "gmm", "ensemble"]:
        v_scores = norm_val_scores[name]
        th = float(np.percentile(v_scores, 99.0))
        thresholds[name] = th
        val_fpr = float((v_scores > th).mean())
        val_fprs[name] = val_fpr
        print(f"   {name.upper():<10} -> Calibrated Threshold: {th:.4f} | Validation Normal FPR: {val_fpr:.2%}")

    # FINAL EVALUATION ON FULL ATTACK DATASET
    print("\n" + "=" * 70)
    print("SWaT ATTACK EVALUATION (449,919 Samples, 35 True Attack Periods, 54,584 Anomalies)")
    print("=" * 70)

    model_display_names = {
        "if": "Isolation Forest",
        "dbscan": "DBSCAN",
        "ae": "Autoencoder",
        "gmm": "GMM",
        "ensemble": "Equal Ensemble"
    }

    eval_records = []
    confusion_matrices = {}

    for key, disp_name in model_display_names.items():
        scores = norm_attack_scores[key]
        th = thresholds[key]
        preds = (scores > th).astype(int)

        # Basic metrics
        roc_auc = float(roc_auc_score(y_attack, scores))
        pr_auc = float(average_precision_score(y_attack, scores))
        prec, rec, f1, _ = precision_recall_fscore_support(y_attack, preds, average="binary", zero_division=0)
        acc = float(accuracy_score(y_attack, preds))

        cm = confusion_matrix(y_attack, preds)
        tn, fp, fn, tp = cm.ravel()
        confusion_matrices[key] = {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "fpr": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
            "tpr": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        }

        # Temporal delay and event metrics
        delay_info = compute_delay_and_events(y_attack, preds, ts_attack)

        rec_dict = {
            "model_key": key,
            "model_name": disp_name,
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "accuracy": round(acc, 4),
            "threshold": round(th, 4),
            "val_fpr": round(val_fprs[key], 4),
            "test_fpr": round(float(fp / (fp + tn)), 4),
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
            "events_detected": delay_info["detected_events"],
            "total_events": delay_info["total_events"],
            "event_detection_rate": round(delay_info["event_detection_rate"], 4),
            "mean_delay_seconds": round(delay_info["mean_delay_s"], 1),
            "median_delay_seconds": round(delay_info["median_delay_s"], 1),
            "max_delay_seconds": round(delay_info["max_delay_s"], 1),
            "training_time_seconds": round(timing.get(f"{key}_train_s", sum(v for k, v in timing.items() if "_train_s" in k)), 2),
            "inference_time_seconds": round(timing.get(f"{key}_inf_s", sum(v for k, v in timing.items() if "_inf_s" in k)), 2),
        }
        eval_records.append(rec_dict)

    df_eval = pd.DataFrame(eval_records)

    # Print Summary Table
    print("\n" + df_eval[["model_name", "roc_auc", "pr_auc", "precision", "recall", "f1",
                          "event_detection_rate", "mean_delay_seconds",
                          "training_time_seconds", "inference_time_seconds"]].to_string(index=False))

    # SCENARIO-LEVEL EVALUATION USING attack_metadata.json
    print("\n" + "=" * 70)
    print("SWaT SCENARIO-LEVEL EVALUATION (Catalog: attack_metadata.json)")
    print("=" * 70)
    meta_path = "data/processed/swat/attack_metadata.json"
    with open(meta_path, "r") as f:
        meta_data = json.load(f)

    scenario_records = []
    for item in meta_data.get("attacks", []):
        atk_id = item["attack_id"]
        start_str = item["start_time"]
        end_str = item["end_time"]
        point = item["attack_point"]
        atk_type = item["attack_type"]

        # Parse start and end timestamps
        try:
            t_start = pd.to_datetime(start_str)
            # Some end_times in metadata are HH:MM:SS on the same date
            if len(str(end_str).strip()) == 8:
                t_end = pd.to_datetime(f"{t_start.strftime('%Y-%m-%d')} {end_str.strip()}")
            else:
                t_end = pd.to_datetime(end_str)
        except Exception:
            continue

        # Find rows corresponding to this scenario
        mask = (ts_attack >= t_start) & (ts_attack <= t_end)
        n_rows = mask.sum()
        if n_rows == 0:
            continue

        # Check model detections
        detected = {}
        for m_key in ["if", "dbscan", "ae", "gmm", "ensemble"]:
            m_preds = (norm_attack_scores[m_key][mask] > thresholds[m_key]).astype(int)
            detected[m_key] = bool(m_preds.any())

        scenario_records.append({
            "attack_id": atk_id,
            "target": point,
            "start": str(t_start),
            "end": str(t_end),
            "duration_s": (t_end - t_start).total_seconds(),
            "detected_if": detected["if"],
            "detected_dbscan": detected["dbscan"],
            "detected_ae": detected["ae"],
            "detected_gmm": detected["gmm"],
            "detected_ensemble": detected["ensemble"],
            "description": atk_type,
        })

    df_scenarios = pd.DataFrame(scenario_records)
    print(f"Evaluated {len(df_scenarios)} mapped attack scenarios:")
    if len(df_scenarios) > 0:
        for m_key in ["if", "dbscan", "ae", "gmm", "ensemble"]:
            det_rate = df_scenarios[f"detected_{m_key}"].mean()
            print(f"   {model_display_names[m_key]:<16} detected {df_scenarios[f'detected_{m_key}'].sum()}/{len(df_scenarios)} scenarios ({det_rate:.1%})")

    # SAVE ARTIFACTS
    print("\n[SAVING RESULTS TO results/swat/]")
    # 1. Model metrics CSV & JSON
    df_eval.to_csv(os.path.join(out_dir, "model_metrics.csv"), index=False)
    with open(os.path.join(out_dir, "model_metrics.json"), "w") as f:
        json.dump(eval_records, f, indent=2)

    # 2. Confusion Matrices
    with open(os.path.join(out_dir, "confusion_matrices.json"), "w") as f:
        json.dump(confusion_matrices, f, indent=2)

    # 3. Scenario evaluation
    df_scenarios.to_csv(os.path.join(out_dir, "scenario_eval.csv"), index=False)

    # 4. Training configuration & provenance
    train_cfg = {
        "dataset": "SWaT",
        "random_seed": 42,
        "train_rows": len(df_train),
        "val_rows": len(df_val),
        "attack_rows": len(df_attack),
        "train_timestamps": {"start": str(train_ts_start), "end": str(train_ts_end)},
        "val_timestamps": {"start": str(val_ts_start), "end": str(val_ts_end)},
        "attack_timestamps": {"start": str(attack_ts_start), "end": str(attack_ts_end)},
        "original_features": raw_feature_cols,
        "zero_variance_features": zero_var_cols,
        "active_features": active_feature_cols,
        "active_feature_count": len(active_feature_cols),
        "scaling": "RobustScaler (fitted on Train Normal only)",
        "models": models_metadata,
        "normalization": "Percentile Normalizer (p1 to p99, fitted on Validation Normal only)",
        "ensemble_weights": {"isolation_forest": 0.25, "dbscan": 0.25, "autoencoder": 0.25, "gmm": 0.25},
        "thresholds": thresholds,
        "validation_fpr": val_fprs,
        "timing": timing,
        "total_elapsed_seconds": round(time.time() - t_start_total, 2),
        "peak_ram_mb": round(get_peak_ram_mb(), 2),
    }
    with open(os.path.join(out_dir, "training_config.json"), "w") as f:
        json.dump(train_cfg, f, indent=2)

    # 5. Scores Parquet (Lightweight: timestamp, label, 4 models + ensemble)
    print("   Writing scores to results/swat/scores.parquet...")
    df_scores = pd.DataFrame({
        "timestamp": ts_attack,
        "is_anomaly": y_attack,
        "score_if": norm_attack_scores["if"],
        "score_dbscan": norm_attack_scores["dbscan"],
        "score_ae": norm_attack_scores["ae"],
        "score_gmm": norm_attack_scores["gmm"],
        "score_ensemble": norm_attack_scores["ensemble"],
    })
    df_scores.to_parquet(os.path.join(out_dir, "scores.parquet"), compression="snappy", index=False)

    # 6. Run Summary Markdown
    summary_md = f"""# SWaT Benchmark Run Summary (Phase 2)

**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}
**Environment:** Python {sys.version.split()[0]} on Windows

## 1. Experimental Setup & Splitting
- **Normal Dataset Total:** {n_total_normal:,} rows (51 physical channels)
- **Train Normal (70%):** {len(df_train):,} rows ({train_ts_start} to {train_ts_end})
- **Validation Normal (30%):** {len(df_val):,} rows ({val_ts_start} to {val_ts_end})
- **Attack Evaluation:** {len(df_attack):,} rows ({attack_ts_start} to {attack_ts_end}, 54,584 anomaly points in 35 periods)
- **Active Features:** {len(active_feature_cols)} physical channels (11 zero-variance channels dropped based on Train Normal)

## 2. Model Performance Comparison
{df_eval[['model_name', 'roc_auc', 'pr_auc', 'precision', 'recall', 'f1', 'event_detection_rate', 'mean_delay_seconds', 'training_time_seconds']].to_markdown(index=False)}

## 3. Threshold Calibration & Discipline
- Thresholds calibrated strictly on **Validation Normal** scores (99th percentile, targeting 1% FPR).
- Attack labels strictly shielded during all preprocessing, model fitting, score normalization, and threshold calibration.
"""
    with open(os.path.join(out_dir, "run_summary.md"), "w") as f:
        f.write(summary_md)

    print("\n" + "=" * 70)
    print(f"PHASE 2 COMPLETED SUCCESSFULLY IN {time.time() - t_start_total:.1f}s!")
    print(f"Results saved to {out_dir}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
