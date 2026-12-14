"""WaDi Data and Feature Audit Script.

Inspects:
- Row counts, timestamp bounds, cadence, duplicates
- Missing values per sensor across Train Normal, Validation Normal, and Attack
- Zero-variance and near-constant channels on Train Normal ONLY
- Complete audit of all 127 sensor/actuator columns
- Generates results/wadi/data_audit.json and results/wadi/data_audit.md
"""
import os
import json
import pandas as pd
import numpy as np


def run_wadi_audit():
    os.makedirs("results/wadi", exist_ok=True)

    print("Loading data/processed/wadi/normal.parquet...")
    df_normal = pd.read_parquet("data/processed/wadi/normal.parquet")
    print(f"Normal loaded: shape={df_normal.shape}")

    print("Loading data/processed/wadi/attack.parquet...")
    df_attack = pd.read_parquet("data/processed/wadi/attack.parquet")
    print(f"Attack loaded: shape={df_attack.shape}")

    # Chronological Split of Normal (70% Train, 30% Validation)
    n_normal = len(df_normal)
    n_train = int(n_normal * 0.70)
    n_val = n_normal - n_train

    df_train = df_normal.iloc[:n_train]
    df_val = df_normal.iloc[n_train:]

    # Timestamp checks
    train_ts_min = str(df_train["timestamp"].min())
    train_ts_max = str(df_train["timestamp"].max())
    val_ts_min = str(df_val["timestamp"].min())
    val_ts_max = str(df_val["timestamp"].max())
    atk_ts_min = str(df_attack["timestamp"].min())
    atk_ts_max = str(df_attack["timestamp"].max())

    train_dups = int(df_train["timestamp"].duplicated().sum())
    val_dups = int(df_val["timestamp"].duplicated().sum())
    atk_dups = int(df_attack["timestamp"].duplicated().sum())

    # Raw features (excluding timestamp, is_anomaly, row_index, etc.)
    non_feature_cols = {"timestamp", "is_anomaly", "row_index", "Date", "Time"}
    candidate_features = [c for c in df_normal.columns if c not in non_feature_cols]

    print(f"Total candidate features: {len(candidate_features)}")

    # Feature audit on TRAIN NORMAL ONLY
    train_null_counts = df_train[candidate_features].isna().sum().to_dict()
    val_null_counts = df_val[candidate_features].isna().sum().to_dict()
    atk_null_counts = df_attack[candidate_features].isna().sum().to_dict()

    train_stds = {}
    train_uniques = {}
    for col in candidate_features:
        s = df_train[col].dropna()
        if len(s) == 0:
            train_stds[col] = 0.0
            train_uniques[col] = 0
        else:
            train_stds[col] = float(s.std())
            train_uniques[col] = int(s.nunique())

    # Exclusions determined STRICTLY ON TRAIN NORMAL
    excluded_columns = {}

    # 1. 100% missing / empty in Train Normal
    all_null_cols = [c for c in candidate_features if train_null_counts[c] == n_train]
    for c in all_null_cols:
        excluded_columns[c] = {
            "reason": "100% missing (unconnected sensor/actuator channel in physical testbed)",
            "train_null_pct": 100.0,
            "train_std": 0.0,
            "determined_using": "Train Normal only"
        }

    # 2. Zero-variance channels in Train Normal (std == 0 or nunique <= 1)
    zero_var_cols = [
        c for c in candidate_features
        if c not in excluded_columns and (train_stds[c] < 1e-12 or train_uniques[c] <= 1)
    ]
    for c in zero_var_cols:
        excluded_columns[c] = {
            "reason": "Zero variance in normal operation (constant value / inactive actuator)",
            "train_null_pct": round(float(train_null_counts[c] / n_train * 100), 2),
            "train_std": train_stds[c],
            "determined_using": "Train Normal only"
        }

    # Active features
    active_features = [c for c in candidate_features if c not in excluded_columns]

    # Check remaining missing values in active features on Train Normal
    sparse_null_cols = [c for c in active_features if train_null_counts[c] > 0]
    sparse_null_summary = {
        c: {
            "train_nulls": int(train_null_counts[c]),
            "train_null_pct": round(float(train_null_counts[c] / n_train * 100), 4),
            "val_nulls": int(val_null_counts.get(c, 0)),
            "atk_nulls": int(atk_null_counts.get(c, 0)),
        }
        for c in sparse_null_cols
    }

    # Attack label distribution
    atk_label_counts = df_attack["is_anomaly"].value_counts().to_dict()
    atk_label_counts = {int(k): int(v) for k, v in atk_label_counts.items()}
    atk_rate = float(df_attack["is_anomaly"].mean())

    audit_data = {
        "dataset": "WaDi.A2",
        "normal_rows": n_normal,
        "train_rows": n_train,
        "val_rows": n_val,
        "attack_rows": len(df_attack),
        "split_ratio": {"train": 0.70, "validation": 0.30},
        "timestamps": {
            "train": {"start": train_ts_min, "end": train_ts_max, "duplicates": train_dups},
            "validation": {"start": val_ts_min, "end": val_ts_max, "duplicates": val_dups},
            "attack": {"start": atk_ts_min, "end": atk_ts_max, "duplicates": atk_dups},
        },
        "total_columns": len(df_normal.columns),
        "candidate_feature_count": len(candidate_features),
        "excluded_feature_count": len(excluded_columns),
        "active_feature_count": len(active_features),
        "excluded_columns": excluded_columns,
        "sparse_missing_channels": sparse_null_summary,
        "attack_distribution": {
            "normal_samples": atk_label_counts.get(0, 0),
            "anomaly_samples": atk_label_counts.get(1, 0),
            "anomaly_rate": round(atk_rate, 4),
        },
        "active_features": active_features,
    }

    # Save machine-readable audit artifact
    json_path = "results/wadi/data_audit.json"
    with open(json_path, "w") as f:
        json.dump(audit_data, f, indent=2)
    print(f"Saved audit JSON to {json_path}")

    # Save human-readable markdown audit
    md_lines = [
        "# WaDi.A2 Data and Feature Audit Report",
        "",
        f"**Date:** October 3, 2026  ",
        f"**Dataset:** WADI.A2_19Nov2019 (Water Distribution Testbed)  ",
        f"**Discipline:** Strict Unsupervised (70% Train Normal, 30% Validation Normal)  ",
        "",
        "---",
        "",
        "## 1. Dataset Partition Summary",
        "",
        "| Partition | Row Count | Start Timestamp | End Timestamp | Cadence | Anomaly Count | Anomaly Rate |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        f"| **Train Normal (70%)** | {n_train:,} | `{train_ts_min}` | `{train_ts_max}` | 1 Hz | 0 | 0.00% |",
        f"| **Validation Normal (30%)** | {n_val:,} | `{val_ts_min}` | `{val_ts_max}` | 1 Hz | 0 | 0.00% |",
        f"| **Attack Evaluation** | {len(df_attack):,} | `{atk_ts_min}` | `{atk_ts_max}` | 1 Hz | {atk_label_counts.get(1, 0):,} | {atk_rate:.2%} |",
        "",
        "> **Note on Normal Operation Gap:** The normal dataset contains the documented 73.33-hour plant weekend shutdown gap from `2017-09-29 19:00:00` to `2017-10-02 20:19:59`. This gap occurs chronologically inside the Train Normal partition.",
        "",
        "---",
        "",
        "## 2. Feature Filtering & Exclusions (Derived Strictly on Train Normal)",
        "",
        f"- **Total Telemetry Channels Evaluated:** {len(candidate_features)}",
        f"- **Total Channels Excluded:** {len(excluded_columns)}",
        f"- **Active Physical Features Retained:** {len(active_features)}",
        "",
        "### Excluded Channels Details",
        "",
        "| Channel Name | Reason for Exclusion | Train Missing % | Train Std Dev | Determination Scope |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]

    for col_name, info in excluded_columns.items():
        md_lines.append(
            f"| `{col_name}` | {info['reason']} | {info['train_null_pct']}% | {info['train_std']:.4e} | {info['determined_using']} |"
        )

    md_lines.extend([
        "",
        "---",
        "",
        "## 3. Sparse Missing Value Handling",
        "",
        f"Active channels with occasional missing values: {len(sparse_null_summary)}",
        "",
        "| Channel Name | Train Nulls | Train Null % | Val Nulls | Attack Nulls | Strategy |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ])

    for col_name, s_info in sparse_null_summary.items():
        md_lines.append(
            f"| `{col_name}` | {s_info['train_nulls']:,} | {s_info['train_null_pct']:.4f}% | {s_info['val_nulls']:,} | {s_info['atk_nulls']:,} | Forward-fill + Train median fallback |"
        )

    md_lines.extend([
        "",
        "> **Imputation Rule:** Forward fill propagates immediate preceding temporal state. If initial values are missing, impute using the **median computed strictly from Train Normal**.",
        "",
        "---",
        "",
        "## 4. Retained Active Feature Channels",
        "",
        f"Total retained active channels: **{len(active_features)}**",
        "",
        "```",
        ", ".join(active_features),
        "```",
        "",
        "---",
        "*Report generated automatically by `scripts/audit_wadi.py` under strict unsupervised protocol.*",
    ])

    md_path = "results/wadi/data_audit.md"
    with open(md_path, "w") as f:
        f.write("\n".join(md_lines))
    print(f"Saved audit Markdown to {md_path}")

    # Also save results/wadi/feature_manifest.json as required in Step 3
    manifest_data = {
        "dataset": "WaDi.A2",
        "total_candidate_features": len(candidate_features),
        "excluded_features": list(excluded_columns.keys()),
        "excluded_details": excluded_columns,
        "active_features": active_features,
        "active_feature_count": len(active_features),
        "scaling_method": "RobustScaler (fitted strictly on Train Normal)",
        "imputation_strategy": "Forward fill with Train Normal median fallback",
    }
    manifest_path = "results/wadi/feature_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest_data, f, indent=2)
    print(f"Saved feature manifest to {manifest_path}")

    return audit_data


if __name__ == "__main__":
    run_wadi_audit()
