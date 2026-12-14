"""Training script for INDRA-IIoT anomaly detection models.

Usage:
    python -m src.training.train --config configs/default.yaml configs/synthetic.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import joblib
import numpy as np
import pandas as pd

from src.data.loaders import load_dataset
from src.preprocessing import prepare_data_splits, PreprocessingPipeline
from src.features import TemporalFeatureEngineer
from src.models import ModelRegistry
from src.ensemble import EnsembleDetector, create_ensemble_from_config
from src.ensemble.threshold import create_threshold_strategy
from src.evaluation import evaluate_detector, evaluate_ensemble, compare_detectors, save_evaluation_results
from src.utils.config import load_config
from src.utils.seeding import set_global_seed


def main():
    parser = argparse.ArgumentParser(description="Train INDRA-IIoT anomaly detection models")
    parser.add_argument("--config", nargs="+", default=["configs/default.yaml", "configs/synthetic.yaml"])
    parser.add_argument("--out", default="models/synthetic/")
    parser.add_argument("--models", nargs="+", default=["isolation_forest", "dbscan", "gmm", "autoencoder"])
    parser.add_argument("--ensemble", action="store_true", default=True)
    parser.add_argument("--evaluate", action="store_true", default=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overrides", type=json.loads, default=None,
                        help='JSON string of config overrides, e.g. \'{"models": {"isolation_forest": {"n_estimators": 500}}}\'')
    args = parser.parse_args()

    # Load config
    cfg = load_config(*args.config, overrides=args.overrides)
    set_global_seed(cfg.get_path("project.random_seed", 42))

    print("=" * 60)
    print("INDRA-IIoT Model Training")
    print("=" * 60)
    # Filter requested models to only those registered and runnable
    available_registered = set(ModelRegistry.list_models())
    selected_models = []
    for m in args.models:
        if m in available_registered:
            selected_models.append(m)
        else:
            print(f"   [WARNING] Model '{m}' is unavailable (missing dependencies like PyTorch). Skipping.")

    if not selected_models:
        raise RuntimeError(f"No runnable models available among {args.models}. Registered models: {list(available_registered)}")

    print(f"Config: {args.config}")
    print(f"Output: {args.out}")
    print(f"Models: {selected_models}")

    # Load dataset
    print("\n[1/6] Loading dataset...")
    dataset = load_dataset("synthetic")
    df = dataset.df
    print(f"   Loaded {len(df)} samples, {len(dataset.feature_cols)} features")

    # Chronological split and preprocessing
    print("\n[2/6] Preprocessing & feature engineering...")
    train_df, val_df, test_df, prep_artifacts = prepare_data_splits(df, cfg)

    # Feature engineering on train
    feature_engineer = TemporalFeatureEngineer(cfg)
    train_features = feature_engineer.fit_transform(train_df)
    val_features = feature_engineer.transform(val_df)
    test_features = feature_engineer.transform(test_df)

    print(f"   Train features: {train_features.shape}")
    print(f"   Val features: {val_features.shape}")
    print(f"   Test features: {test_features.shape}")

    # Save preprocessing artifacts
    os.makedirs(args.out, exist_ok=True)
    prep_artifacts.save(os.path.join(args.out, "preprocessing"))
    feature_engineer.save(os.path.join(args.out, "preprocessing", "feature_engineer.joblib"))
    feature_engineer.get_metadata().save(os.path.join(args.out, "preprocessing", "feature_metadata.json"))

    # Prepare labels
    y_train = train_df["is_anomaly"].values.astype(int) if "is_anomaly" in train_df.columns else np.zeros(len(train_df))
    y_val = val_df["is_anomaly"].values.astype(int) if "is_anomaly" in val_df.columns else np.zeros(len(val_df))
    y_test = test_df["is_anomaly"].values.astype(int) if "is_anomaly" in test_df.columns else np.zeros(len(test_df))

    # Use only normal data for training (unsupervised)
    train_normal_mask = y_train == 0
    val_normal_mask = y_val == 0
    X_train_normal = train_features[train_normal_mask].values
    X_val_normal = val_features[val_normal_mask].values
    X_test = test_features.values

    print(f"   Normal train samples: {train_normal_mask.sum()}")
    print(f"   Normal val samples: {val_normal_mask.sum()}")

    # Train individual models
    print("\n[3/6] Training individual models...")
    models = {}
    for model_name in selected_models:
        print(f"   Training {model_name}...")
        start = time.time()
        model_config = dict(cfg.get_path(f"models.{model_name}", {}))
        model = ModelRegistry.create(model_name, config=model_config, random_state=cfg.get_path("project.random_seed", 42))
        model.fit(X_train_normal)
        models[model_name] = model
        elapsed = time.time() - start
        print(f"     Done in {elapsed:.1f}s")

    # Save individual models
    for name, model in models.items():
        model.save(os.path.join(args.out, name))

    # Create and fit ensemble
    print("\n[4/6] Creating ensemble...")
    ensemble = create_ensemble_from_config(cfg, model_names=selected_models)
    ensemble.fit(X_train_normal)
    ensemble.save(os.path.join(args.out, "ensemble"))
    print("   Ensemble created and saved")

    # Threshold calibration on validation normal data
    print("\n[5/6] Calibrating threshold...")
    threshold_cfg = dict(cfg.get_path("threshold", {}))
    threshold_strategy = create_threshold_strategy(threshold_cfg)
    val_scores = ensemble.score_samples(X_val_normal).anomaly_score
    threshold_strategy.fit(val_scores)
    print(f"   Threshold calibrated: {threshold_strategy.get_threshold():.4f}")

    # Save threshold strategy
    import joblib
    joblib.dump(threshold_strategy, os.path.join(args.out, "threshold_strategy.joblib"))

    # Evaluation
    if args.evaluate:
        print("\n[6/6] Evaluating on test set...")
        detectors = {**models, "ensemble": ensemble}
        results = compare_detectors(detectors, X_test, y_test)
        print("\n" + "=" * 60)
        print("EVALUATION RESULTS")
        print("=" * 60)
        print(results.to_string(index=False))

        # Detailed evaluation
        eval_results = {}
        for name, detector in detectors.items():
            if name == "ensemble":
                result = evaluate_ensemble(detector, X_test, y_test)
            else:
                result = evaluate_detector(detector, X_test, y_test)
            eval_results[name] = result

        save_evaluation_results(eval_results, os.path.join(args.out, "evaluation_results.json"))
        print(f"\n   Results saved to {args.out}/evaluation_results.json")

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Models saved to: {args.out}")


if __name__ == "__main__":
    main()