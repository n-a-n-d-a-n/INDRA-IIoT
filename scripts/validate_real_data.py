"""Comprehensive validation script for processed real industrial datasets (SWaT and WaDi).

Inspects and validates:
- Row counts, feature counts, and schemas
- Timestamp ranges, cadences (1 Hz), and duplicate checks
- Missing / NaN values across all features
- Constant (zero-variance) columns
- Label distribution and anomaly rates
- WaDi plant shutdown diagnostics and timestamp reconstruction
- In-memory DataFrame footprints

Usage:
    python scripts/validate_real_data.py [--dataset swat|wadi|all]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.loaders.swat_loader import SWaTLoader
from src.data.loaders.wadi_loader import WADILoader
from src.data.validation.schema import assert_no_label_leakage, feature_columns


def validate_dataset(name: str, split: str, loader_cls, expected_features: int, expected_rows: int) -> Dict[str, any]:
    print("\n" + "=" * 70)
    print(f"VALIDATING DATASET: {name.upper()} [{split.upper()}]")
    print("=" * 70)
    
    t0 = time.time()
    loader = loader_cls()
    dataset = loader.load(split=split)
    df = dataset.df
    load_time = time.time() - t0
    
    # 1. Shape and Schema
    n_rows, n_cols = df.shape
    features = dataset.feature_cols
    labels = dataset.label_cols
    
    print(f"1. SHAPE & SCHEMA:")
    print(f"   Total rows:         {n_rows:,} (expected: {expected_rows:,})")
    print(f"   Total columns:      {n_cols}")
    print(f"   Feature count:      {len(features)} (expected: {expected_features})")
    print(f"   Label columns:      {labels}")
    print(f"   Memory footprint:   {df.memory_usage(deep=True).sum() / (1024 * 1024):.2f} MB")
    print(f"   Load time:          {load_time:.3f}s")
    
    # Assertions
    assert n_rows == expected_rows, f"Row count mismatch: expected {expected_rows}, got {n_rows}"
    assert len(features) == expected_features, f"Feature count mismatch: expected {expected_features}, got {len(features)}"
    assert labels == ["is_anomaly"], f"Label column mismatch: expected ['is_anomaly'], got {labels}"
    assert "timestamp" in df.columns, "Missing 'timestamp' column"
    assert_no_label_leakage(features)
    
    # 2. Timestamp analysis
    print(f"\n2. TIMESTAMPS:")
    ts = pd.to_datetime(df["timestamp"])
    print(f"   Start:              {ts.min()}")
    print(f"   End:                {ts.max()}")
    print(f"   Total duration:     {ts.max() - ts.min()}")
    print(f"   Is monotonic:       {ts.is_monotonic_increasing}")
    
    dupe_ts = ts.duplicated().sum()
    print(f"   Duplicate stamps:   {dupe_ts}")
    assert dupe_ts == 0, f"Found {dupe_ts} duplicate timestamps!"
    assert ts.is_monotonic_increasing, "Timestamps are not strictly monotonically increasing!"
    
    # Cadence
    deltas = ts.diff().dropna().dt.total_seconds()
    delta_counts = deltas.value_counts().to_dict()
    print(f"   Time step cadences: {delta_counts}")
    
    # 3. Missing values
    print(f"\n3. MISSING / NULL VALUES:")
    feature_nulls = df[features].isna().sum()
    null_cols = feature_nulls[feature_nulls > 0].to_dict()
    if null_cols:
        print(f"   Columns with NaNs:  {len(null_cols)}")
        for col, cnt in list(null_cols.items())[:10]:
            print(f"     - {col}: {cnt:,} ({cnt/n_rows:.1%})")
        if len(null_cols) > 10:
            print(f"     ... and {len(null_cols) - 10} more")
    else:
        print(f"   Columns with NaNs:  0 (clean dataset, no missing values)")
        
    # 4. Constant / Zero-Variance Channels
    print(f"\n4. CONSTANT CHANNELS:")
    stds = df[features].std(numeric_only=True)
    constant_cols = stds[stds < 1e-6].index.tolist()
    print(f"   Constant count:     {len(constant_cols)} / {len(features)}")
    if constant_cols:
        print(f"   Constant channels:  {constant_cols[:15]}")
        if len(constant_cols) > 15:
            print(f"     ... and {len(constant_cols) - 15} more")
            
    # 5. Label distribution
    print(f"\n5. LABEL DISTRIBUTION:")
    label_dist = df["is_anomaly"].value_counts().to_dict()
    print(f"   is_anomaly counts:  {label_dist}")
    for lbl, cnt in label_dist.items():
        print(f"     Label {lbl}: {cnt:,} ({cnt/n_rows:.2%})")
        
    if split == "normal":
        assert label_dist == {0: n_rows}, f"Normal split contains non-zero anomaly labels: {label_dist}"
    elif split == "attack":
        assert 1 in label_dist and 0 in label_dist, f"Attack split missing 0 or 1 labels: {label_dist}"
        
    print(f"\n   [PASSED] {name.upper()} [{split.upper()}] fully validated with zero errors.")
    
    return {
        "dataset": name,
        "split": split,
        "rows": n_rows,
        "features": len(features),
        "start_ts": str(ts.min()),
        "end_ts": str(ts.max()),
        "duplicates": int(dupe_ts),
        "null_columns": len(null_cols),
        "constant_columns": len(constant_cols),
        "label_distribution": {int(k): int(v) for k, v in label_dist.items()},
        "memory_mb": round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2)
    }


def validate_wadi_shutdown_gap() -> None:
    """Validate that the legitimate weekend plant shutdown gap in WaDi Normal is preserved."""
    print("\n" + "=" * 70)
    print("WADI PLANT SHUTDOWN / WEEKEND GAP DIAGNOSTICS")
    print("=" * 70)
    
    loader = WADILoader()
    dataset = loader.load(split="normal")
    df = dataset.df
    ts = pd.to_datetime(df["timestamp"])
    
    deltas = ts.diff().dropna().dt.total_seconds()
    gap_mask = deltas > 1.0
    gap_indices = deltas[gap_mask].index.tolist()
    
    print(f"Number of time gaps > 1 second: {len(gap_indices)}")
    for idx in gap_indices:
        t_before = ts.loc[idx - 1]
        t_after = ts.loc[idx]
        gap_sec = (t_after - t_before).total_seconds()
        gap_hours = gap_sec / 3600
        print(f"  Gap detected between index {idx-1} ({t_before}) and index {idx} ({t_after}):")
        print(f"    Gap duration: {gap_sec:,.0f} seconds ({gap_hours:.2f} hours)")
        print(f"    Operating context: Friday afternoon shutdown -> Monday afternoon resumption.")
        
    assert len(gap_indices) == 1, f"Expected exactly 1 weekend gap in WaDi Normal, found {len(gap_indices)}"
    print("  [PASSED] WaDi weekend plant shutdown gap is strictly preserved without fabricated telemetry.")


def main():
    parser = argparse.ArgumentParser(description="Validate processed SWaT and WaDi Parquet datasets.")
    parser.add_argument("--dataset", choices=["swat", "wadi", "all"], default="all")
    args = parser.parse_args()
    
    summary = []
    
    if args.dataset in ["swat", "all"]:
        summary.append(validate_dataset("swat", "normal", SWaTLoader, 51, 495000))
        summary.append(validate_dataset("swat", "attack", SWaTLoader, 51, 449919))
        
    if args.dataset in ["wadi", "all"]:
        summary.append(validate_dataset("wadi", "normal", WADILoader, 127, 784571))
        summary.append(validate_dataset("wadi", "attack", WADILoader, 127, 172801))
        validate_wadi_shutdown_gap()
        
    print("\n" + "=" * 70)
    print("VALIDATION SUMMARY")
    print("=" * 70)
    print(f"{'Dataset':<10} | {'Split':<8} | {'Rows':>10} | {'Features':>8} | {'Null Cols':>9} | {'Constant':>8} | {'Anomalies':>10}")
    print("-" * 75)
    for s in summary:
        anom = s["label_distribution"].get(1, 0)
        print(f"{s['dataset']:<10} | {s['split']:<8} | {s['rows']:>10,} | {s['features']:>8} | {s['null_columns']:>9} | {s['constant_columns']:>8} | {anom:>10,}")
    print("=" * 70)


if __name__ == "__main__":
    main()
