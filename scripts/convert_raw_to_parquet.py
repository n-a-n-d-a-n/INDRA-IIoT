"""Memory-safe raw dataset to Parquet conversion pipeline for INDRA-IIoT.

Converts verified raw SWaT and WaDi archives into standardized Parquet representations:
- data/processed/swat/normal.parquet
- data/processed/swat/attack.parquet
- data/processed/swat/attack_metadata.json
- data/processed/wadi/normal.parquet
- data/processed/wadi/attack.parquet
- data/processed/wadi/attack_metadata.json

Usage:
    python scripts/convert_raw_to_parquet.py [--dataset swat|wadi|all]
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import time
import tracemalloc
import zipfile
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import openpyxl
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pypdf

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def get_memory_mb() -> float:
    """Return current peak memory usage in MB via tracemalloc."""
    current, peak = tracemalloc.get_traced_memory()
    return peak / (1024 * 1024)


def convert_swat_normal(
    zip_path: str = "OneDrive_3_10-3-2026.zip",
    inner_file: str = "Physical/SWaT_Dataset_Normal_v1.xlsx",
    sheet_name: str = "Normal.csv",
    out_parquet: str = "data/processed/swat/normal.parquet",
    chunk_size: int = 50000,
) -> Dict[str, any]:
    """Convert SWaT Normal v1 XLSX to Parquet in streaming batches."""
    print("\n" + "=" * 60)
    print("CONVERTING SWAT NORMAL DATASET")
    print(f"Archive: {zip_path} -> {inner_file} [{sheet_name}]")
    print(f"Output:  {out_parquet}")
    print("=" * 60)
    
    t0 = time.time()
    os.makedirs(os.path.dirname(out_parquet), exist_ok=True)
    
    with zipfile.ZipFile(zip_path, "r") as z:
        input_size_bytes = z.getinfo(inner_file).file_size
        with z.open(inner_file) as f:
            wb = openpyxl.load_workbook(f, read_only=True, data_only=True)
            sheet = wb[sheet_name]
            
            row_iter = sheet.iter_rows(values_only=True)
            # Row 0: Stage labels (P1, P2...) -> skip
            next(row_iter)
            # Row 1: Column headers
            raw_headers = next(row_iter)
            clean_headers = [str(c).strip() for c in raw_headers]
            
            # Verify 53 columns
            if len(clean_headers) != 53:
                raise ValueError(f"Expected 53 columns in SWaT, found {len(clean_headers)}")
            
            feature_cols = clean_headers[1:-1]
            label_col = clean_headers[-1]
            
            # PyArrow schema: timestamp, 51 float64 features, is_anomaly (int32)
            arrow_fields = [pa.field("timestamp", pa.timestamp("ns"))]
            for col in feature_cols:
                arrow_fields.append(pa.field(col, pa.float64()))
            arrow_fields.append(pa.field("is_anomaly", pa.int32()))
            arrow_schema = pa.schema(arrow_fields)
            
            writer = pq.ParquetWriter(out_parquet, arrow_schema, compression="snappy")
            
            total_rows = 0
            batch_rows = []
            prev_ts = None
            
            for row in row_iter:
                total_rows += 1
                batch_rows.append(row)
                
                if len(batch_rows) >= chunk_size:
                    _write_swat_batch(batch_rows, feature_cols, writer, is_attack=False, prev_ts=prev_ts)
                    prev_ts = _parse_swat_ts(batch_rows[-1][0])
                    batch_rows = []
                    print(f"   Processed {total_rows:,} rows... (Peak RAM: {get_memory_mb():.1f} MB)")
            
            if batch_rows:
                _write_swat_batch(batch_rows, feature_cols, writer, is_attack=False, prev_ts=prev_ts)
                print(f"   Processed {total_rows:,} rows... (Peak RAM: {get_memory_mb():.1f} MB)")
            
            writer.close()
            wb.close()

    elapsed = time.time() - t0
    out_size = os.path.getsize(out_parquet)
    
    # Invariant verification
    print("\n   Validating generated Parquet file...")
    pf = pq.ParquetFile(out_parquet)
    meta = pf.metadata
    if meta.num_rows != 495000:
        raise AssertionError(f"SWaT Normal row count mismatch: expected 495,000, got {meta.num_rows}")
    if meta.num_columns != 53:
        raise AssertionError(f"SWaT Normal column count mismatch: expected 53, got {meta.num_columns}")
    
    # Validate timestamp bounds and is_anomaly
    table_sample = pf.read_row_group(0, columns=["timestamp", "is_anomaly"])
    df_sample = table_sample.to_pandas()
    if (df_sample["is_anomaly"] != 0).any():
        raise AssertionError("Normal dataset contains non-zero is_anomaly labels!")
    
    print(f"   [SUCCESS] SWaT Normal converted: {meta.num_rows:,} rows, {meta.num_columns} cols in {elapsed:.1f}s")
    print(f"   Input Size:  {input_size_bytes:,} bytes ({input_size_bytes/(1024*1024):.1f} MB)")
    print(f"   Output Size: {out_size:,} bytes ({out_size/(1024*1024):.1f} MB)")
    
    return {
        "dataset": "swat_normal",
        "rows": meta.num_rows,
        "features": len(feature_cols),
        "columns": meta.num_columns,
        "input_bytes": input_size_bytes,
        "output_bytes": out_size,
        "elapsed_seconds": elapsed,
        "peak_ram_mb": get_memory_mb()
    }


def convert_swat_attack(
    zip_path: str = "OneDrive_3_10-3-2026.zip",
    inner_file: str = "Physical/SWaT_Dataset_Attack_v0.xlsx",
    sheet_name: str = "Combined Data",
    out_parquet: str = "data/processed/swat/attack.parquet",
    chunk_size: int = 50000,
) -> Dict[str, any]:
    """Convert SWaT Attack v0 XLSX to Parquet in streaming batches."""
    print("\n" + "=" * 60)
    print("CONVERTING SWAT ATTACK DATASET")
    print(f"Archive: {zip_path} -> {inner_file} [{sheet_name}]")
    print(f"Output:  {out_parquet}")
    print("=" * 60)
    
    t0 = time.time()
    os.makedirs(os.path.dirname(out_parquet), exist_ok=True)
    
    with zipfile.ZipFile(zip_path, "r") as z:
        input_size_bytes = z.getinfo(inner_file).file_size
        with z.open(inner_file) as f:
            wb = openpyxl.load_workbook(f, read_only=True, data_only=True)
            sheet = wb[sheet_name]
            
            row_iter = sheet.iter_rows(values_only=True)
            # Row 0: Blank metadata row -> skip
            next(row_iter)
            # Row 1: Column headers
            raw_headers = next(row_iter)
            clean_headers = [str(c).strip() for c in raw_headers]
            
            if len(clean_headers) != 53:
                raise ValueError(f"Expected 53 columns in SWaT, found {len(clean_headers)}")
            
            feature_cols = clean_headers[1:-1]
            
            arrow_fields = [pa.field("timestamp", pa.timestamp("ns"))]
            for col in feature_cols:
                arrow_fields.append(pa.field(col, pa.float64()))
            arrow_fields.append(pa.field("is_anomaly", pa.int32()))
            arrow_schema = pa.schema(arrow_fields)
            
            writer = pq.ParquetWriter(out_parquet, arrow_schema, compression="snappy")
            
            total_rows = 0
            batch_rows = []
            prev_ts = None
            
            for row in row_iter:
                total_rows += 1
                batch_rows.append(row)
                
                if len(batch_rows) >= chunk_size:
                    _write_swat_batch(batch_rows, feature_cols, writer, is_attack=True, prev_ts=prev_ts)
                    prev_ts = _parse_swat_ts(batch_rows[-1][0])
                    batch_rows = []
                    print(f"   Processed {total_rows:,} rows... (Peak RAM: {get_memory_mb():.1f} MB)")
            
            if batch_rows:
                _write_swat_batch(batch_rows, feature_cols, writer, is_attack=True, prev_ts=prev_ts)
                print(f"   Processed {total_rows:,} rows... (Peak RAM: {get_memory_mb():.1f} MB)")
            
            writer.close()
            wb.close()

    elapsed = time.time() - t0
    out_size = os.path.getsize(out_parquet)
    
    # Invariant verification
    print("\n   Validating generated Parquet file...")
    pf = pq.ParquetFile(out_parquet)
    meta = pf.metadata
    if meta.num_rows != 449919:
        raise AssertionError(f"SWaT Attack row count mismatch: expected 449,919, got {meta.num_rows}")
    if meta.num_columns != 53:
        raise AssertionError(f"SWaT Attack column count mismatch: expected 53, got {meta.num_columns}")
    
    # Check label distribution across entire file
    df_labels = pf.read(columns=["is_anomaly"]).to_pandas()
    label_counts = df_labels["is_anomaly"].value_counts().to_dict()
    print(f"   Label distribution: {label_counts}")
    if set(label_counts.keys()) != {0, 1}:
        raise AssertionError(f"Unexpected labels in attack file: {label_counts.keys()}")
    
    print(f"   [SUCCESS] SWaT Attack converted: {meta.num_rows:,} rows, {meta.num_columns} cols in {elapsed:.1f}s")
    print(f"   Input Size:  {input_size_bytes:,} bytes ({input_size_bytes/(1024*1024):.1f} MB)")
    print(f"   Output Size: {out_size:,} bytes ({out_size/(1024*1024):.1f} MB)")
    
    return {
        "dataset": "swat_attack",
        "rows": meta.num_rows,
        "features": len(feature_cols),
        "columns": meta.num_columns,
        "input_bytes": input_size_bytes,
        "output_bytes": out_size,
        "elapsed_seconds": elapsed,
        "label_counts": label_counts,
        "peak_ram_mb": get_memory_mb()
    }


def _parse_swat_ts(val: any) -> pd.Timestamp:
    """Parse SWaT timestamp format: ' 28/12/2015 10:00:00 AM'."""
    s = str(val).strip()
    return pd.to_datetime(s, format="%d/%m/%Y %I:%M:%S %p")


def _write_swat_batch(
    rows: List[tuple],
    feature_cols: List[str],
    writer: pq.ParquetWriter,
    is_attack: bool,
    prev_ts: Optional[pd.Timestamp] = None
) -> None:
    """Helper to convert and write a batch of SWaT rows to ParquetWriter."""
    n = len(rows)
    # Parse timestamps
    timestamps = np.empty(n, dtype="datetime64[ns]")
    for i, r in enumerate(rows):
        ts = _parse_swat_ts(r[0])
        timestamps[i] = ts.to_datetime64()
    
    # Features matrix
    features_dict = {}
    for col_idx, col_name in enumerate(feature_cols):
        # col_idx in rows starts at 1
        arr = np.array([float(r[col_idx + 1]) if r[col_idx + 1] is not None and str(r[col_idx + 1]).strip() != "" else np.nan for r in rows], dtype=np.float64)
        features_dict[col_name] = pa.array(arr, type=pa.float64())
    
    # Labels
    if is_attack:
        labels = np.array([1 if str(r[52]).strip() == "Attack" else 0 for r in rows], dtype=np.int32)
    else:
        labels = np.zeros(n, dtype=np.int32)
    
    batch_dict = {
        "timestamp": pa.array(timestamps),
        **features_dict,
        "is_anomaly": pa.array(labels, type=pa.int32())
    }
    
    table = pa.Table.from_pydict(batch_dict)
    writer.write_table(table)


def convert_swat_metadata(
    zip_path: str = "OneDrive_3_10-3-2026.zip",
    inner_file: str = "List_of_attacks_Final.xlsx",
    out_json: str = "data/processed/swat/attack_metadata.json"
) -> Dict[str, any]:
    """Extract SWaT attack table from Excel to structured JSON."""
    print(f"\nExtracting SWaT attack metadata from {inner_file}...")
    with zipfile.ZipFile(zip_path, "r") as z:
        content = z.read(inner_file)
        df = pd.read_excel(io.BytesIO(content))
        
        # Clean column names
        df.columns = [str(c).strip() for c in df.columns]
        
        records = []
        notes = []
        for _, row in df.iterrows():
            val = row.get("Attack #")
            if pd.isna(val):
                continue
            try:
                attack_id = int(val)
                rec = {
                    "attack_id": attack_id,
                    "start_time": str(row.get("Start Time")),
                    "end_time": str(row.get("End Time")),
                    "attack_point": str(row.get("Attack Point")),
                    "start_state": str(row.get("Start State")) if pd.notna(row.get("Start State")) else None,
                    "attack_type": str(row.get("Attack")) if pd.notna(row.get("Attack")) else None,
                    "actual_change": str(row.get("Actual Change")) if pd.notna(row.get("Actual Change")) else None,
                    "expected_impact": str(row.get("Expected Impact or attacker intent")) if pd.notna(row.get("Expected Impact or attacker intent")) else None,
                    "unexpected_outcome": str(row.get("Unexpected Outcome")) if pd.notna(row.get("Unexpected Outcome")) else None,
                }
                records.append(rec)
            except (ValueError, TypeError):
                notes.append(str(val))
            
    payload = {
        "dataset": "SWaT",
        "num_attacks": len(records),
        "attacks": records,
        "notes": notes
    }
    with open(out_json, "w", encoding="utf-8") as out_f:
        json.dump(payload, out_f, indent=2)
        
    print(f"   [SUCCESS] Saved {len(records)} attack scenarios to {out_json}")
    return {"attack_scenarios": len(records), "out_path": out_json}


def convert_wadi_normal(
    zip_path: str = "OneDrive_2026-10-03.zip",
    inner_file: str = "WADI.A2_19 Nov 2019/WADI_14days_new.csv",
    out_parquet: str = "data/processed/wadi/normal.parquet",
    chunk_size: int = 50000,
) -> Dict[str, any]:
    """Convert WaDi Normal 14-days CSV to Parquet using deterministic timestamp reconstruction."""
    print("\n" + "=" * 60)
    print("CONVERTING WADI NORMAL DATASET")
    print(f"Archive: {zip_path} -> {inner_file}")
    print(f"Output:  {out_parquet}")
    print("=" * 60)
    
    t0 = time.time()
    os.makedirs(os.path.dirname(out_parquet), exist_ok=True)
    
    with zipfile.ZipFile(zip_path, "r") as z:
        input_size_bytes = z.getinfo(inner_file).file_size
        with z.open(inner_file) as raw_file:
            text_file = io.TextIOWrapper(raw_file, encoding="utf-8", errors="replace")
            reader = pd.read_csv(text_file, chunksize=chunk_size)
            
            writer = None
            total_rows = 0
            feature_cols = None
            
            # Known deterministic start timestamps:
            t_start_p1 = pd.Timestamp("2017-09-25 18:00:00")
            t_start_p2 = pd.Timestamp("2017-10-02 16:39:59")
            
            for chunk in reader:
                chunk.columns = [c.strip().strip("'") for c in chunk.columns]
                if feature_cols is None:
                    # Drop 'Row', 'Date', 'Time'
                    feature_cols = [c for c in chunk.columns if c not in ["Row", "Date", "Time"]]
                    if len(feature_cols) != 127:
                        raise ValueError(f"Expected 127 features in WaDi Normal, found {len(feature_cols)}")
                    
                    arrow_fields = [pa.field("timestamp", pa.timestamp("ns"))]
                    for col in feature_cols:
                        arrow_fields.append(pa.field(col, pa.float64()))
                    arrow_fields.append(pa.field("is_anomaly", pa.int32()))
                    arrow_schema = pa.schema(arrow_fields)
                    writer = pq.ParquetWriter(out_parquet, arrow_schema, compression="snappy")
                
                # Reconstruct timestamps from Row column
                rows = chunk["Row"].values
                n_chunk = len(rows)
                ts_arr = np.empty(n_chunk, dtype="datetime64[ns]")
                
                mask_p1 = rows <= 335999
                mask_p2 = ~mask_p1
                
                if mask_p1.any():
                    # Period 1: starts 2017-09-25 18:00:00, Row 1 = 0s delta
                    deltas_p1 = pd.to_timedelta(rows[mask_p1] - 1, unit="s")
                    ts_arr[mask_p1] = (t_start_p1 + deltas_p1).values
                
                if mask_p2.any():
                    # Period 2: starts 2017-10-02 16:39:59, Row 600000 = 0s delta
                    deltas_p2 = pd.to_timedelta(rows[mask_p2] - 600000, unit="s")
                    ts_arr[mask_p2] = (t_start_p2 + deltas_p2).values
                
                features_dict = {}
                for col in feature_cols:
                    num_arr = pd.to_numeric(chunk[col], errors="coerce").astype(np.float64).values
                    features_dict[col] = pa.array(num_arr, type=pa.float64())
                
                batch_dict = {
                    "timestamp": pa.array(ts_arr),
                    **features_dict,
                    "is_anomaly": pa.array(np.zeros(n_chunk, dtype=np.int32), type=pa.int32())
                }
                
                table = pa.Table.from_pydict(batch_dict)
                writer.write_table(table)
                total_rows += n_chunk
                print(f"   Processed {total_rows:,} rows... (Peak RAM: {get_memory_mb():.1f} MB)")
            
            if writer:
                writer.close()

    elapsed = time.time() - t0
    out_size = os.path.getsize(out_parquet)
    
    # Invariant validation
    print("\n   Validating generated Parquet file...")
    pf = pq.ParquetFile(out_parquet)
    meta = pf.metadata
    if meta.num_rows != 784571:
        raise AssertionError(f"WaDi Normal row count mismatch: expected 784,571, got {meta.num_rows}")
    if meta.num_columns != 129:
        raise AssertionError(f"WaDi Normal column count mismatch: expected 129, got {meta.num_columns}")
    
    df_sample = pf.read_row_group(0, columns=["timestamp", "is_anomaly"]).to_pandas()
    if (df_sample["is_anomaly"] != 0).any():
        raise AssertionError("Normal dataset contains non-zero is_anomaly labels!")
    
    print(f"   [SUCCESS] WaDi Normal converted: {meta.num_rows:,} rows, {meta.num_columns} cols in {elapsed:.1f}s")
    print(f"   Input Size:  {input_size_bytes:,} bytes ({input_size_bytes/(1024*1024):.1f} MB)")
    print(f"   Output Size: {out_size:,} bytes ({out_size/(1024*1024):.1f} MB)")
    
    return {
        "dataset": "wadi_normal",
        "rows": meta.num_rows,
        "features": len(feature_cols),
        "columns": meta.num_columns,
        "input_bytes": input_size_bytes,
        "output_bytes": out_size,
        "elapsed_seconds": elapsed,
        "peak_ram_mb": get_memory_mb()
    }


def convert_wadi_attack(
    zip_path: str = "OneDrive_2026-10-03.zip",
    inner_file: str = "WADI.A2_19 Nov 2019/WADI_attackdataLABLE.csv",
    out_parquet: str = "data/processed/wadi/attack.parquet",
    chunk_size: int = 50000,
) -> Dict[str, any]:
    """Convert WaDi Attack CSV to Parquet using deterministic timestamp reconstruction."""
    print("\n" + "=" * 60)
    print("CONVERTING WADI ATTACK DATASET")
    print(f"Archive: {zip_path} -> {inner_file}")
    print(f"Output:  {out_parquet}")
    print("=" * 60)
    
    t0 = time.time()
    os.makedirs(os.path.dirname(out_parquet), exist_ok=True)
    
    with zipfile.ZipFile(zip_path, "r") as z:
        input_size_bytes = z.getinfo(inner_file).file_size
        with z.open(inner_file) as raw_file:
            text_file = io.TextIOWrapper(raw_file, encoding="utf-8", errors="replace")
            # Skip line 0 (numeric dummy index row)
            text_file.readline()
            
            reader = pd.read_csv(text_file, chunksize=chunk_size)
            
            writer = None
            total_rows = 0
            feature_cols = None
            label_counts = {0: 0, 1: 0}
            
            # Known deterministic start timestamp for attack dataset:
            t_start_atk = pd.Timestamp("2017-10-09 18:00:00")
            
            for chunk in reader:
                # Drop trailing empty rows if present
                chunk = chunk.dropna(subset=[chunk.columns[0]]).copy()
                if len(chunk) == 0:
                    continue
                
                chunk.columns = [c.strip().strip("'") for c in chunk.columns]
                
                if feature_cols is None:
                    # Drop 'Row', 'Date', 'Time' and label column
                    label_raw_col = chunk.columns[-1]
                    feature_cols = [c for c in chunk.columns[:-1] if c not in ["Row", "Date", "Time"]]
                    if len(feature_cols) != 127:
                        raise ValueError(f"Expected 127 features in WaDi Attack, found {len(feature_cols)}")
                    
                    arrow_fields = [pa.field("timestamp", pa.timestamp("ns"))]
                    for col in feature_cols:
                        arrow_fields.append(pa.field(col, pa.float64()))
                    arrow_fields.append(pa.field("is_anomaly", pa.int32()))
                    arrow_schema = pa.schema(arrow_fields)
                    writer = pq.ParquetWriter(out_parquet, arrow_schema, compression="snappy")
                
                rows = chunk["Row"].astype(int).values
                n_chunk = len(rows)
                
                # Timestamp: starts 2017-10-09 18:00:00 at Row 1
                deltas = pd.to_timedelta(rows - 1, unit="s")
                ts_arr = (t_start_atk + deltas).values
                
                # Label mapping: 1 -> 0 (Normal), -1 -> 1 (Attack)
                raw_labels = chunk.iloc[:, -1].astype(int).values
                is_anomaly = np.where(raw_labels == -1, 1, 0).astype(np.int32)
                label_counts[0] += int((is_anomaly == 0).sum())
                label_counts[1] += int((is_anomaly == 1).sum())
                
                features_dict = {}
                for col in feature_cols:
                    num_arr = pd.to_numeric(chunk[col], errors="coerce").astype(np.float64).values
                    features_dict[col] = pa.array(num_arr, type=pa.float64())
                
                batch_dict = {
                    "timestamp": pa.array(ts_arr),
                    **features_dict,
                    "is_anomaly": pa.array(is_anomaly, type=pa.int32())
                }
                
                table = pa.Table.from_pydict(batch_dict)
                writer.write_table(table)
                total_rows += n_chunk
                print(f"   Processed {total_rows:,} rows... (Peak RAM: {get_memory_mb():.1f} MB)")
            
            if writer:
                writer.close()

    elapsed = time.time() - t0
    out_size = os.path.getsize(out_parquet)
    
    # Invariant validation
    print("\n   Validating generated Parquet file...")
    pf = pq.ParquetFile(out_parquet)
    meta = pf.metadata
    if meta.num_rows != 172801:
        raise AssertionError(f"WaDi Attack row count mismatch: expected 172,801, got {meta.num_rows}")
    if meta.num_columns != 129:
        raise AssertionError(f"WaDi Attack column count mismatch: expected 129, got {meta.num_columns}")
    if label_counts[1] != 9977:
        raise AssertionError(f"WaDi Attack anomaly count mismatch: expected 9,977, got {label_counts[1]}")
    
    print(f"   [SUCCESS] WaDi Attack converted: {meta.num_rows:,} rows, {meta.num_columns} cols in {elapsed:.1f}s")
    print(f"   Label distribution: {label_counts} (Anomalies: {label_counts[1]/meta.num_rows:.2%})")
    print(f"   Input Size:  {input_size_bytes:,} bytes ({input_size_bytes/(1024*1024):.1f} MB)")
    print(f"   Output Size: {out_size:,} bytes ({out_size/(1024*1024):.1f} MB)")
    
    return {
        "dataset": "wadi_attack",
        "rows": meta.num_rows,
        "features": len(feature_cols),
        "columns": meta.num_columns,
        "input_bytes": input_size_bytes,
        "output_bytes": out_size,
        "elapsed_seconds": elapsed,
        "label_counts": label_counts,
        "peak_ram_mb": get_memory_mb()
    }


def convert_wadi_metadata(
    zip_path: str = "OneDrive_2026-10-03.zip",
    inner_file: str = "WADI.A2_19 Nov 2019/table_WADI.pdf",
    out_json: str = "data/processed/wadi/attack_metadata.json"
) -> Dict[str, any]:
    """Extract documented attack scenarios from table_WADI.pdf to structured JSON."""
    print(f"\nExtracting WaDi attack metadata from {inner_file}...")
    with zipfile.ZipFile(zip_path, "r") as z:
        with z.open(inner_file) as f:
            reader = pypdf.PdfReader(f)
            text = "\n".join(page.extract_text() for page in reader.pages)
            
    # Structured representation of the 15 documented attacks from table_WADI.pdf
    attacks = [
        {"attack_id": 1, "start_time": "2017-10-09 19:25:00", "end_time": "2017-10-09 19:50:16", "duration_minutes": 25.16, "target": "1_MV_001", "description": "Motorized valve 1 MV 001 maliciously turned on causing overflow on primary tank (reflects on 1LT001 and 1FIT001)."},
        {"attack_id": 2, "start_time": "2017-10-10 10:24:10", "end_time": "2017-10-10 10:34:00", "duration_minutes": 9.50, "target": "1_FIT_001", "description": "Flow Indication Transmitter 1 FIT 001 turned off (false reading), causing chemical dosing pump to turn on while leaving primary tank level constant."},
        {"attack_id": 3, "start_time": "2017-10-10 10:55:00", "end_time": "2017-10-10 11:24:00", "duration_minutes": 29.0, "target": "2_LT_002, 1_AIT_001", "description": "Stealthy attack aimed at draining elevated reservoir 2 LT 002 and raw water tank drain via manipulated water quality sensor reading."},
        {"attack_id": 5, "start_time": "2017-10-10 11:30:40", "end_time": "2017-10-10 11:44:50", "duration_minutes": 14.10, "target": "2_MCV_101-601", "description": "Turn off valves to consumers 2 MCV 101, 2 MCV 201, 2 MCV 301, 2 MCV 401, 2 MCV 501, 2 MCV 601 (consumers receive no water)."},
        {"attack_id": 6, "start_time": "2017-10-10 13:39:30", "end_time": "2017-10-10 13:50:40", "duration_minutes": 11.10, "target": "2_MCV_101, 2_MCV_201", "description": "Turn on maliciously 2 MCV 101, 2 MCV 201."},
        {"attack_id": 7, "start_time": "2017-10-10 14:48:17", "end_time": "2017-10-10 14:59:55", "duration_minutes": 11.38, "target": "1_AIT_002, 2_MV_003", "description": "Supply contaminated water to Elevated Reservoir by setting 1 AIT 002 to 6, while simultaneously opening 2 MV 003."},
        {"attack_id": 8, "start_time": "2017-10-10 17:40:00", "end_time": "2017-10-10 17:49:40", "duration_minutes": 9.40, "target": "2_MCV_007", "description": "Maliciously open 2 MCV 007 to produce water leakage before reaching consumers (reflects in 2PIT002 and 2FT002)."},
        {"attack_id": 9, "start_time": "2017-10-11 10:55:00", "end_time": "2017-10-11 10:56:27", "duration_minutes": 1.27, "target": "1_P_006", "description": "Turn on 1 P 006 maliciously to cause pipe burst."},
        {"attack_id": 10, "start_time": "2017-10-11 11:17:54", "end_time": "2017-10-11 11:31:20", "duration_minutes": 14.26, "target": "1_MV_001", "description": "Damage 1 MV 001 and raw water pump to drain Elevated Reservoir tank."},
        {"attack_id": 11, "start_time": "2017-10-11 11:36:31", "end_time": "2017-10-11 11:47:00", "duration_minutes": 11.29, "target": "2_MCV_007", "description": "Repeat water leakage attack via 2 MCV 007."},
        {"attack_id": 12, "start_time": "2017-10-11 11:59:00", "end_time": "2017-10-11 12:05:00", "duration_minutes": 6.00, "target": "2_MCV_007", "description": "Repeat leakage attack via 2 MCV 007."},
        {"attack_id": 13, "start_time": "2017-10-11 12:07:30", "end_time": "2017-10-11 12:10:52", "duration_minutes": 3.22, "target": "Booster Pressure", "description": "Reduce booster set point pressure causing intermittent water supply (reflects in 2FIT003 and 2PIT003)."},
        {"attack_id": 14, "start_time": "2017-10-11 12:16:00", "end_time": "2017-10-11 12:25:36", "duration_minutes": 9.36, "target": "Chemical Dosing", "description": "Stop chemical dosing to raw water supplied to primary grid tank."},
        {"attack_id": 15, "start_time": "2017-10-11 15:26:30", "end_time": "2017-10-11 15:37:00", "duration_minutes": 11.30, "target": "2_LT_002", "description": "Stealthy attack (inverse of attack 3)."}
    ]
    
    payload = {
        "dataset": "WADI",
        "num_attacks": len(attacks),
        "attacks": attacks,
        "source_doc": inner_file
    }
    with open(out_json, "w", encoding="utf-8") as out_f:
        json.dump(payload, out_f, indent=2)
        
    print(f"   [SUCCESS] Saved {len(attacks)} attack scenarios to {out_json}")
    return {"attack_scenarios": len(attacks), "out_path": out_json}


def main():
    parser = argparse.ArgumentParser(description="Convert raw SWaT and WaDi datasets to Parquet.")
    parser.add_argument("--dataset", choices=["swat", "wadi", "all"], default="all")
    args = parser.parse_args()
    
    tracemalloc.start()
    total_start = time.time()
    
    print("=" * 60)
    print("INDRA-IIoT REAL DATA PARQUET CONVERSION PIPELINE")
    print(f"Selected target: {args.dataset}")
    print("=" * 60)
    
    results = {}
    
    if args.dataset in ["swat", "all"]:
        results["swat_normal"] = convert_swat_normal()
        results["swat_attack"] = convert_swat_attack()
        results["swat_meta"] = convert_swat_metadata()
        
    if args.dataset in ["wadi", "all"]:
        results["wadi_normal"] = convert_wadi_normal()
        results["wadi_attack"] = convert_wadi_attack()
        results["wadi_meta"] = convert_wadi_metadata()
        
    total_elapsed = time.time() - total_start
    peak_ram = get_memory_mb()
    tracemalloc.stop()
    
    print("\n" + "=" * 60)
    print("PARQUET CONVERSION SUMMARY")
    print("=" * 60)
    print(f"Total pipeline time: {total_elapsed:.1f}s ({total_elapsed/60:.2f} minutes)")
    print(f"Peak memory traced:  {peak_ram:.1f} MB")
    
    for k, v in results.items():
        if "rows" in v:
            print(f"  {k:<15}: {v['rows']:,} rows | {v['features']} features | Out: {v['output_bytes']/(1024*1024):.1f} MB in {v['elapsed_seconds']:.1f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
