"""Schema validation and the enforced separation between ground-truth labels
and model input features.

This is deliberately simple (no external schema-validation dependency) but
it is the single place that defines which columns are "labels" (never to be
used as unsupervised model input) versus "features" (sensor/actuator data).
"""
from __future__ import annotations

from typing import List

import pandas as pd

LABEL_COLUMNS = [
    "is_anomaly",
    "anomaly_type",
    "anomaly_id",
    "Normal/Attack",
    "Attack LABLE",
    "Attack LABLE (1:No Attack, -1:Attack)",
]
NON_FEATURE_COLUMNS = ["timestamp", "operating_mode", "Row", "Date", "Time"] + LABEL_COLUMNS


def feature_columns(df: pd.DataFrame) -> List[str]:
    """Columns that are safe to feed into unsupervised models (no labels, no timestamp)."""
    return [c for c in df.columns if c not in NON_FEATURE_COLUMNS and not any(
        lbl.lower() in c.lower() for lbl in ["is_anomaly", "normal/attack", "attack lable"]
    )]


def assert_no_label_leakage(columns: List[str]) -> None:
    leaked = []
    for c in columns:
        c_clean = str(c).strip().strip("'")
        if c_clean in LABEL_COLUMNS or any(
            pattern.lower() == c_clean.lower()
            for pattern in LABEL_COLUMNS
        ) or "is_anomaly" in c_clean.lower() or "attack lable" in c_clean.lower() or "normal/attack" in c_clean.lower():
            leaked.append(c)
    if leaked:
        raise ValueError(
            f"Ground-truth label column(s) {leaked} must not be used as model "
            "input features. This project is unsupervised: labels exist only "
            "for post-hoc evaluation."
        )


def validate_schema(df: pd.DataFrame) -> List[str]:
    """Run basic structural checks on a generated/loaded dataset. Returns a
    list of human-readable warning strings (empty list == no issues found)."""
    warnings: List[str] = []

    if "timestamp" not in df.columns:
        warnings.append("Missing required 'timestamp' column.")
    else:
        ts = pd.to_datetime(df["timestamp"])
        if not ts.is_monotonic_increasing:
            warnings.append("Timestamps are not monotonically increasing.")
        if ts.duplicated().any():
            warnings.append(f"{ts.duplicated().sum()} duplicate timestamps found.")

    if "operating_mode" not in df.columns:
        warnings.append("Missing 'operating_mode' column.")

    n_rows = len(df)
    if n_rows == 0:
        warnings.append("Dataset is empty.")
        return warnings

    numeric_cols = [c for c in feature_columns(df) if pd.api.types.is_numeric_dtype(df[c])]
    if len(numeric_cols) < 20:
        warnings.append(
            f"Only {len(numeric_cols)} numeric sensor columns found; expected 50-100+."
        )

    if "is_anomaly" in df.columns:
        frac = df["is_anomaly"].mean()
        if frac > 0.30:
            warnings.append(
                f"Anomalous rows make up {frac:.1%} of the dataset -- anomalies should "
                "be a minority; long normal periods are required for unsupervised training."
            )
        if frac == 0:
            warnings.append("No anomalies present in dataset (is_anomaly is all False).")

    n_dupe_rows = df.duplicated(subset=[c for c in df.columns if c != "timestamp"]).sum()
    if n_dupe_rows > 0:
        warnings.append(f"{n_dupe_rows} fully duplicate (non-timestamp) rows found.")

    return warnings
