"""Generate an EDA report (stats + plots) for a generated dataset.

Usage:
    python -m scripts.eda_report --data data/raw/synthetic/synthetic_dataset.parquet \
        --events data/raw/synthetic/anomaly_events.csv --out reports/eda_synthetic/
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data.validation.schema import feature_columns, validate_schema  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/synthetic/synthetic_dataset.parquet")
    parser.add_argument("--events", default="data/raw/synthetic/anomaly_events.csv")
    parser.add_argument("--out", default="reports/eda_synthetic/")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    df = pd.read_parquet(args.data)
    events = pd.read_csv(args.events) if os.path.exists(args.events) else pd.DataFrame()

    warnings = validate_schema(df)
    numeric_cols = [c for c in feature_columns(df) if pd.api.types.is_numeric_dtype(df[c])]

    summary = {
        "n_rows": len(df),
        "n_columns": len(df.columns),
        "n_numeric_sensor_columns": len(numeric_cols),
        "time_range": [str(df["timestamp"].min()), str(df["timestamp"].max())],
        "operating_mode_counts": df["operating_mode"].value_counts().to_dict(),
        "anomaly_fraction": float(df["is_anomaly"].mean()),
        "n_anomaly_events": int(len(events)),
        "anomaly_type_counts": (
            events["anomaly_type"].value_counts().to_dict() if len(events) else {}
        ),
        "missing_value_fraction": float(df[numeric_cols].isna().mean().mean()),
        "validation_warnings": warnings,
    }

    with open(os.path.join(args.out, "summary_stats.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    df[numeric_cols].describe().T.to_csv(os.path.join(args.out, "per_sensor_describe.csv"))

    # --- Plot 1: operating mode timeline -------------------------------
    fig, ax = plt.subplots(figsize=(12, 2.2))
    modes = df["operating_mode"].astype("category")
    ax.scatter(df["timestamp"], modes.cat.codes, s=2)
    ax.set_yticks(range(len(modes.cat.categories)))
    ax.set_yticklabels(modes.cat.categories)
    ax.set_title("Operating regime over time")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "regime_timeline.png"), dpi=120)
    plt.close(fig)

    # --- Plot 2: example correlated sensors for train 1 -----------------
    train1_cols = [c for c in ["FIT_101", "PIT_101", "LIT_101", "P_101_SPD"] if c in df.columns]
    if train1_cols:
        fig, axes = plt.subplots(len(train1_cols), 1, figsize=(12, 2.0 * len(train1_cols)), sharex=True)
        if len(train1_cols) == 1:
            axes = [axes]
        window = slice(0, min(7200, len(df)))
        for ax, col in zip(axes, train1_cols):
            ax.plot(df["timestamp"].iloc[window], df[col].iloc[window], linewidth=0.6)
            ax.set_ylabel(col, fontsize=8)
            anom = df["is_anomaly"].iloc[window]
            if anom.any():
                ax.fill_between(
                    df["timestamp"].iloc[window], df[col].iloc[window].min(), df[col].iloc[window].max(),
                    where=anom.values, color="red", alpha=0.15,
                )
        axes[0].set_title("Train 1 process variables (first 2h) -- shaded regions = injected anomalies")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "train1_timeseries.png"), dpi=120)
        plt.close(fig)

    # --- Plot 3: correlation heatmap for a representative subset --------
    subset_cols = [c for c in numeric_cols if c.split("_")[0] in ("FIT", "PIT", "LIT", "TIT", "AIT")][:24]
    corr = df[subset_cols].corr()
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(subset_cols)))
    ax.set_yticks(range(len(subset_cols)))
    ax.set_xticklabels(subset_cols, rotation=90, fontsize=6)
    ax.set_yticklabels(subset_cols, fontsize=6)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Sensor correlation matrix (subset)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "correlation_heatmap.png"), dpi=120)
    plt.close(fig)

    # --- Plot 4: anomaly type distribution -------------------------------
    if len(events):
        fig, ax = plt.subplots(figsize=(7, 4))
        events["anomaly_type"].value_counts().plot(kind="bar", ax=ax)
        ax.set_title("Injected anomaly events by type")
        ax.set_ylabel("count")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "anomaly_type_counts.png"), dpi=120)
        plt.close(fig)

    print(json.dumps(summary, indent=2, default=str))
    print(f"\nEDA report written to {args.out}")


if __name__ == "__main__":
    main()
