"""CLI entrypoint for generating the synthetic industrial dataset.

Usage:
    python -m src.data.generator.generate
    python -m src.data.generator.generate --config configs/synthetic.yaml --out data/raw/synthetic/
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

# Allow running as `python -m src.data.generator.generate` from repo root.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from src.data.generator.anomalies import AnomalyInjector  # noqa: E402
from src.data.generator.process_simulator import ProcessSimulator, RegimeSchedule  # noqa: E402
from src.data.validation.schema import validate_schema  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.seeding import set_global_seed  # noqa: E402


def _freq_seconds(freq_str: str) -> int:
    freq_str = freq_str.strip().lower()
    if freq_str.endswith("s"):
        return int(float(freq_str[:-1]))
    raise ValueError(f"Only second-based frequencies are currently supported, got {freq_str}")


def _duration_seconds(duration_str: str) -> int:
    s = duration_str.strip().lower()
    unit = s[-1]
    value = float(s[:-1])
    mult = {"s": 1, "m": 60, "h": 3600, "d": 86400}[unit]
    return int(value * mult)


def generate_dataset(cfg) -> tuple:
    """Core generation function, reusable from tests and notebooks.

    Returns (df, events_df, meta_dict).
    """
    gen_cfg = cfg.get_path("generator")
    seed = gen_cfg["seed"]
    set_global_seed(seed)

    freq_s = _freq_seconds(gen_cfg.get("sampling_frequency", "1s"))
    duration_s = _duration_seconds(gen_cfg["duration"])
    schedule = RegimeSchedule.from_config(gen_cfg["regime_schedule"])

    t0 = time.time()
    sim = ProcessSimulator(
        n_trains=gen_cfg["n_trains"],
        duration_s=duration_s,
        freq_s=freq_s,
        seed=seed,
        ambient_noise_std=gen_cfg.get("ambient_noise_std", 0.02),
        regime_schedule=schedule,
    )
    df = sim.generate()
    sim_time = time.time() - t0

    events_df = None
    anomaly_cfg = gen_cfg.get("anomalies", {})
    if anomaly_cfg.get("enabled", True):
        injector = AnomalyInjector(seed=seed)
        df, events_df = injector.inject(
            df,
            anomaly_types=anomaly_cfg.get("types", []),
            max_anomaly_fraction=anomaly_cfg.get("max_anomaly_fraction", 0.08),
        )

    warnings = validate_schema(df)

    meta = {
        "seed": seed,
        "n_rows": len(df),
        "n_trains": gen_cfg["n_trains"],
        "n_columns": len(df.columns),
        "duration_s": duration_s,
        "sampling_frequency_s": freq_s,
        "simulation_time_s": round(sim_time, 3),
        "n_anomaly_events": 0 if events_df is None else len(events_df),
        "anomaly_fraction": float(df["is_anomaly"].mean()) if "is_anomaly" in df.columns else 0.0,
        "validation_warnings": warnings,
    }
    return df, events_df, meta


def main():
    parser = argparse.ArgumentParser(description="Generate INDRA-IIoT synthetic dataset")
    parser.add_argument("--config", nargs="+", default=["configs/default.yaml", "configs/synthetic.yaml"])
    parser.add_argument("--out", default="data/raw/synthetic/")
    parser.add_argument("--overrides", type=json.loads, default=None,
                        help='JSON string of config overrides, e.g. \'{"generator": {"duration": "10m", "n_trains": 2}}\'')
    args = parser.parse_args()

    cfg = load_config(*args.config, overrides=args.overrides)
    df, events_df, meta = generate_dataset(cfg)

    os.makedirs(args.out, exist_ok=True)
    data_path = os.path.join(args.out, "synthetic_dataset.parquet")
    events_path = os.path.join(args.out, "anomaly_events.csv")
    meta_path = os.path.join(args.out, "generation_metadata.json")

    df.to_parquet(data_path, index=False)
    if events_df is not None:
        events_df.to_csv(events_path, index=False)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, default=str)

    print(f"Generated dataset: {data_path}")
    print(f"  rows={meta['n_rows']} cols={meta['n_columns']} "
          f"anomaly_fraction={meta['anomaly_fraction']:.4f} "
          f"events={meta['n_anomaly_events']}")
    if meta["validation_warnings"]:
        print("Validation warnings:")
        for w in meta["validation_warnings"]:
            print(f"  - {w}")
    else:
        print("Validation: no issues found.")


if __name__ == "__main__":
    main()
