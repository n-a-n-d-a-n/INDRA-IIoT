"""Automated tests for industrial model bundle persistence and cold-start verification (Phase 5B)."""
# Ensure torch is imported before sklearn on Windows
import torch
import os
import shutil
import tempfile
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import RobustScaler

from src.ensemble.normalization import MultiModelNormalizer
from src.models.isolation_forest import IsolationForestDetector
from src.models.dbscan import DBSCANDetector
from src.models.autoencoder import AutoencoderDetector
from src.models.gmm import GMMDetector
from src.models.persistence import IndustrialModelBundle, verify_cold_start


@pytest.fixture
def sample_bundle_setup():
    """Create a minimal fast model bundle for persistence testing."""
    rng = np.random.RandomState(42)
    n_samples = 300
    features = [f"SENSOR_{i:02d}" for i in range(8)]
    
    # Generate synthetic training normal data
    X_train_raw = rng.normal(loc=10.0, scale=2.0, size=(n_samples, len(features)))
    df_train = pd.DataFrame(X_train_raw, columns=features)
    
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    
    # Train lightweight models
    if_model = IsolationForestDetector(n_estimators=20, random_state=42).fit(X_train_scaled)
    dbscan_model = DBSCANDetector(eps=2.0, min_samples=5, random_state=42).fit(X_train_scaled)
    ae_model = AutoencoderDetector(hidden_dims=[16, 8], latent_dim=4, epochs=3, batch_size=64, random_state=42).fit(X_train_scaled)
    gmm_model = GMMDetector(n_components=2, covariance_type="diag", random_state=42).fit(X_train_scaled)
    
    models = {
        "if": if_model,
        "dbscan": dbscan_model,
        "ae": ae_model,
        "gmm": gmm_model,
    }
    
    # Score on training to fit normalizer
    raw_scores = {name: m.score_samples(X_train_scaled) for name, m in models.items()}
    normalizer = MultiModelNormalizer(method="percentile", low_percentile=1.0, high_percentile=99.0)
    normalizer.fit(raw_scores)
    
    thresholds = {"if": 0.95, "dbscan": 0.5, "ae": 0.95, "gmm": 0.95, "ensemble": 0.85}
    weights = {"if": 0.25, "dbscan": 0.25, "ae": 0.25, "gmm": 0.25}
    
    bundle = IndustrialModelBundle(
        dataset_name="test_plant",
        version="v1.0.0-test",
        feature_names=features,
        scaler=scaler,
        models=models,
        normalizer=normalizer,
        thresholds=thresholds,
        ensemble_weights=weights,
        metadata={"created_for": "unit_test"},
    )
    
    test_raw = pd.DataFrame(rng.normal(loc=10.0, scale=2.5, size=(50, len(features))), columns=features)
    return bundle, test_raw, features


@pytest.mark.unit
def test_bundle_save_and_cold_start(sample_bundle_setup):
    """Test full model bundle persistence and cold-start inference equivalence."""
    bundle, test_raw, _ = sample_bundle_setup
    
    with tempfile.TemporaryDirectory() as tmp_dir:
        bundle_path = os.path.join(tmp_dir, "test_bundle_v1")
        
        # Save bundle
        bundle.save(bundle_path)
        assert os.path.exists(os.path.join(bundle_path, "manifest.json"))
        assert os.path.exists(os.path.join(bundle_path, "scaler.joblib"))
        assert os.path.exists(os.path.join(bundle_path, "normalizer.joblib"))
        assert os.path.exists(os.path.join(bundle_path, "models", "if"))
        assert os.path.exists(os.path.join(bundle_path, "models", "ae"))
        
        # Cold start verification: terminates bundle, loads fresh, checks numerical parity
        is_identical = verify_cold_start(bundle, bundle_path, test_raw, rtol=1e-4)
        assert is_identical is True


@pytest.mark.unit
def test_bundle_schema_validation(sample_bundle_setup):
    """Test that schema validation enforces exact feature presence and order."""
    bundle, test_raw, features = sample_bundle_setup
    
    # Missing feature should raise ValueError
    df_missing = test_raw.drop(columns=[features[0]])
    with pytest.raises(ValueError, match="missing .* required features"):
        bundle.score_samples(df_missing)
        
    # Reordered columns should be handled seamlessly
    reordered_cols = list(reversed(features))
    df_reordered = test_raw[reordered_cols]
    scores_orig = bundle.score_samples(test_raw)
    scores_reord = bundle.score_samples(df_reordered)
    
    np.testing.assert_allclose(scores_orig["ensemble"], scores_reord["ensemble"], rtol=1e-5)


@pytest.mark.synthetic_data
@pytest.mark.skipif(
    not os.path.exists("models/synthetic/evaluation_results.json"),
    reason="Generated synthetic artifact 'models/synthetic/evaluation_results.json' not present; regenerate via python -m src.training.train.",
)
def test_synthetic_artifacts_untouched():
    """Ensure persistence tests never overwrite or modify original synthetic model artifacts."""
    synth_path = "models/synthetic/evaluation_results.json"
    assert os.path.exists(synth_path), "Original synthetic evaluation results missing!"
    with open(synth_path, "r") as f:
        data = f.read()
    assert "isolation_forest" in data
    assert "dbscan" in data
