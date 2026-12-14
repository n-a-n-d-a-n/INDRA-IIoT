# Models Directory Guide — INDRA-IIoT

Serialized trained model artifacts (`.joblib`, `.pt`, `.npy`) are excluded from this public repository via `.gitignore` and can be regenerated locally from code.

---

## 1. Implemented Model Architectures (`src/models/`)

All detectors inherit from `BaseAnomalyDetector` (`src/models/base.py`) and output continuous anomaly scores normalized so higher values indicate stronger anomaly evidence:

| Model | Module | Mechanism & Configuration |
| :--- | :--- | :--- |
| **Isolation Forest** | `src/models/isolation_forest.py` | Scikit-learn `IsolationForest` (`n_estimators=200`, `random_state=42` offline; `n_estimators=50` online) scoring negated path-length decision function |
| **DBSCAN** | `src/models/dbscan.py` | Density clustering (`eps=2.5`, `min_samples=10`, optional 10-component PCA) projecting test samples to nearest core-point distance |
| **Autoencoder** | `src/models/autoencoder.py` | PyTorch MLP encoder-decoder (`[128, 64, 32]`, `latent_dim=16`, 30 epochs offline; `[16, 8]`, `latent_dim=4`, 5 epochs online) using per-sample MSE reconstruction error |
| **Gaussian Mixture Model** | `src/models/gmm.py` | `GaussianMixture` (`n_components=4`, `covariance_type="diag"` offline; `n_components=3` online) scoring negative log-likelihood |
| **Ensemble & Thresholding** | `src/ensemble/` | Percentile (`p1`–`p99`) / robust-scale normalization, equal-weight or stability-weighted fusion, and 99th-percentile static or adaptive thresholds |

---

## 2. Training Entry Points

- **Synthetic Training Pipeline:** `python -m src.training.train --config configs/default.yaml configs/synthetic.yaml --out models/synthetic/`
- **Interactive Notebook:** `INDRA-IIoT_Training.ipynb` (runs synthetic generation + 4-model training)
- **SWaT Benchmark Evaluation:** `python scripts/train_swat.py` (outputs score streams & metrics to `results/swat/`)
- **WaDi.A2 Benchmark Evaluation:** `python scripts/train_wadi.py` (outputs score streams & metrics to `results/wadi/`)
- **Live Online Baseline Fitting:** `OnlineAnomalyDetector.fit_baseline()` in `src/simulation/online_detector.py` (auto-runs in memory when launching the Interactive Process Simulator)

---

## 3. Generated Model Files & Serialization Formats

Running `src/training/train.py` populates `models/synthetic/`:

- **Preprocessing:** `preprocessing/preprocessing_artifacts.joblib`, `preprocessing/feature_engineer.joblib`, `preprocessing/feature_names.json`, `preprocessing/feature_metadata.json`
- **Isolation Forest:** `isolation_forest/isolation_forest_model.joblib`, `isolation_forest_meta.json`
- **DBSCAN:** `dbscan/dbscan_model.joblib`, `dbscan_scaler.joblib`, `dbscan_pca.joblib`, `dbscan_nn.joblib`, `dbscan_core_points.npy`, `dbscan_core_labels.npy`, `dbscan_meta.json`
- **GMM:** `gmm/gmm_model.joblib`, `gmm_scaler.joblib`, `gmm_meta.json`
- **Autoencoder:** `autoencoder/autoencoder_model.pt` (PyTorch weights), `autoencoder_scaler.joblib`, `autoencoder_meta.json`
- **Ensemble:** `ensemble/ensemble_config.json`, `ensemble/normalizer.joblib`, component checkpoints mirrored under `ensemble/<model>/`, plus `threshold_strategy.joblib` and `evaluation_results.json`
- **Unified Persistence Bundle:** `IndustrialModelBundle` (`src/models/persistence.py`) supports versioned save/load with schema validation and cold-start parity.

---

## 4. Model Regeneration

To regenerate the synthetic data and retrain all synthetic models locally:

```bash
python -m src.data.generator.generate --config configs/default.yaml configs/synthetic.yaml --out data/raw/synthetic/
python -m src.training.train --config configs/default.yaml configs/synthetic.yaml --out models/synthetic/
```

---

## 5. Offline Models vs. Online Digital Twin Models

| Aspect | Offline Benchmark / Synthetic Models | Phase 8 Online Simulator Models (`OnlineAnomalyDetector`) |
| :--- | :--- | :--- |
| **Input Schema** | 40 SWaT channels, 93 WaDi channels, or 92+ engineered synthetic temporal features | 26 raw channels from `LiveIndustrialSimulator` (`train_1`, `train_2`, intake) |
| **Models Used** | Isolation Forest, DBSCAN, Autoencoder, GMM | Lightweight Isolation Forest (50 trees), Autoencoder (`[16, 8]`, latent 4), GMM (3 components) |
| **Physics Coupling** | Offline evaluation on precomputed streams; `ProcessConsistencyMonitor` (Phase 6D) | Live per-step `ProcessConsistencyMonitor` checking pump-flow & tank invariants |
| **Persistence Needed?** | Synthetic saves to `models/synthetic/`; SWaT/WaDi dashboard reads `results/*/scores.parquet` | **Zero disk dependency** — fits freshly in memory from normal baseline simulation (`seed=42`) |

---

## 6. Inference Requirements

- **Interactive Process Simulator (Dashboard default mode) & Telemetry Protocol Stream:** Work immediately out-of-the-box with zero pretrained files on disk.
- **SWaT & WaDi Benchmark Dashboard Tabs:** Aggregate model metrics (`results/*/model_metrics.*`, `confusion_matrices.json`) are included; full timeline charts, sensor explorers, scenario tables, and attack replays require regenerating `data/processed/` and `results/*/scores.parquet` locally from authorized SUTD datasets (see `data/README.md`).
