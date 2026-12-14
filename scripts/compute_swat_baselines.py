"""Compute baseline statistics on SWaT Train Normal for all 40 active channels.

Derivation Discipline:
- Derived ONLY from the first 70% of SWaT Normal (346,500 samples).
- Never touches validation or attack data.
"""
import os
import json
import pandas as pd
import numpy as np


def compute_sensor_baselines(
    normal_parquet_path: str = "data/processed/swat/normal.parquet",
    training_config_path: str = "results/swat/training_config.json",
    output_path: str = "results/swat/sensor_baselines.json",
) -> dict:
    # 1. Load active feature names
    with open(training_config_path, "r") as f:
        cfg = json.load(f)
    active_cols = cfg.get("active_features", [])

    # 2. Load Train Normal slice (first 346,500 rows)
    df_normal = pd.read_parquet(normal_parquet_path)
    train_rows = cfg.get("train_rows", 346500)
    df_train = df_normal.iloc[:train_rows]

    # 3. Compute baseline statistics
    baselines = {}
    for col in active_cols:
        series = df_train[col].astype(float)
        mean_val = float(series.mean())
        std_val = float(series.std())
        median_val = float(series.median())
        q25 = float(series.quantile(0.25))
        q75 = float(series.quantile(0.75))
        min_val = float(series.min())
        max_val = float(series.max())

        baselines[col] = {
            "mean": round(mean_val, 4),
            "std": round(std_val if std_val > 1e-8 else 1.0, 4),
            "median": round(median_val, 4),
            "q25": round(q25, 4),
            "q75": round(q75, 4),
            "iqr": round(q75 - q25, 4),
            "min": round(min_val, 4),
            "max": round(max_val, 4),
        }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(baselines, f, indent=2)

    print(f"Successfully computed and saved baselines for {len(baselines)} active channels to {output_path}")
    return baselines


if __name__ == "__main__":
    compute_sensor_baselines()
