"""Tests for INDRA-IIoT core pipeline components."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing import PreprocessingPipeline, split_chronological
from src.features import TemporalFeatureEngineer
from src.models import ModelRegistry, IsolationForestDetector, DBSCANDetector, GMMDetector
from src.ensemble import EnsembleDetector, create_threshold_strategy
from src.evaluation import evaluate_detector, compare_detectors
from src.utils.config import load_config
from src.utils.seeding import set_global_seed

pytestmark = pytest.mark.unit


def _small_dataset():
    """Create a minimal test dataset."""
    n = 200
    df = pd.DataFrame({
        'timestamp': pd.date_range('2026-01-01', periods=n, freq='1s'),
        'operating_mode': ['normal'] * n,
        'FIT_101': np.random.randn(n),
        'PIT_101': np.random.randn(n),
        'LIT_101': np.random.randn(n),
        'is_anomaly': [False] * n,
    })
    # Add a few anomalies at the end
    df.loc[180:, 'is_anomaly'] = True
    df.loc[180:, 'FIT_101'] += 5.0
    return df


def test_preprocessing_split():
    df = _small_dataset()
    train, val, test = split_chronological(df, 0.6, 0.2, 0.2)
    assert len(train) == 120
    assert len(val) == 40
    assert len(test) == 40
    # Check chronological order
    assert train['timestamp'].max() < val['timestamp'].min()
    assert val['timestamp'].max() < test['timestamp'].min()


def test_feature_engineering():
    df = _small_dataset()
    cfg = load_config('configs/default.yaml')
    fe = TemporalFeatureEngineer(cfg)
    X = df[['FIT_101', 'PIT_101', 'LIT_101']]
    train_feat = fe.fit_transform(X)
    val_feat = fe.transform(X)
    assert train_feat.shape[0] == 200
    assert val_feat.shape[1] == train_feat.shape[1]
    assert len(fe.get_feature_names()) > 0


def test_isolation_forest():
    df = _small_dataset()
    X = df[['FIT_101', 'PIT_101', 'LIT_101']].values
    y = df['is_anomaly'].values.astype(int)
    normal_X = X[y == 0]
    
    model = IsolationForestDetector(n_estimators=10, random_state=42)
    model.fit(normal_X)
    scores = model.score_samples(X)
    assert scores.shape == (200,)
    assert scores.min() >= 0.0 and scores.max() <= 1.0


def test_dbscan():
    df = _small_dataset()
    X = df[['FIT_101', 'PIT_101', 'LIT_101']].values
    y = df['is_anomaly'].values.astype(int)
    normal_X = X[y == 0]
    
    model = DBSCANDetector(eps=1.5, min_samples=3, use_pca=False, random_state=42)
    model.fit(normal_X)
    scores = model.score_samples(X)
    assert scores.shape == (200,)
    assert scores.min() >= 0.0 and scores.max() <= 1.0


def test_gmm():
    df = _small_dataset()
    X = df[['FIT_101', 'PIT_101', 'LIT_101']].values
    y = df['is_anomaly'].values.astype(int)
    normal_X = X[y == 0]
    
    model = GMMDetector(n_components=2, covariance_type='diag', random_state=42)
    model.fit(normal_X)
    scores = model.score_samples(X)
    assert scores.shape == (200,)
    assert scores.min() >= 0.0 and scores.max() <= 1.0


def test_ensemble():
    df = _small_dataset()
    X = df[['FIT_101', 'PIT_101', 'LIT_101']].values
    y = df['is_anomaly'].values.astype(int)
    normal_X = X[y == 0]
    
    ensemble = EnsembleDetector({
        'isolation_forest': {'n_estimators': 10},
        'dbscan': {'eps': 1.5, 'min_samples': 3, 'use_pca': False},
        'gmm': {'n_components': 2, 'covariance_type': 'diag'},
    }, random_state=42)
    ensemble.fit(normal_X)
    result = ensemble.score_samples(X)
    assert result.anomaly_score.shape == (200,)
    assert 'isolation_forest' in result.model_scores
    assert 'dbscan' in result.model_scores
    assert 'gmm' in result.model_scores


def test_threshold_strategies():
    normal_scores = np.random.rand(100) * 0.3
    
    static = create_threshold_strategy({'method': 'static', 'static_percentile': 95})
    static.fit(normal_scores)
    assert 0 <= static.get_threshold() <= 1
    
    adaptive = create_threshold_strategy({'method': 'adaptive', 'adaptive': {'percentile': 95, 'lookback_window': 50, 'min_history': 10}})
    adaptive.fit(normal_scores)
    assert 0 <= adaptive.get_threshold() <= 1


def test_evaluation():
    df = _small_dataset()
    X = df[['FIT_101', 'PIT_101', 'LIT_101']].values
    y = df['is_anomaly'].values.astype(int)
    normal_X = X[y == 0]
    
    model = IsolationForestDetector(n_estimators=10, random_state=42)
    model.fit(normal_X)
    
    result = evaluate_detector(model, X, y, threshold=0.5)
    assert hasattr(result, 'detection')
    assert hasattr(result, 'temporal')
    assert hasattr(result, 'latency')
    assert 0 <= result.detection.roc_auc <= 1


def test_compare_detectors():
    df = _small_dataset()
    X = df[['FIT_101', 'PIT_101', 'LIT_101']].values
    y = df['is_anomaly'].values.astype(int)
    normal_X = X[y == 0]
    
    detectors = {
        'if': IsolationForestDetector(n_estimators=10, random_state=42),
        'gmm': GMMDetector(n_components=2, covariance_type='diag', random_state=42),
    }
    for d in detectors.values():
        d.fit(normal_X)
    
    results = compare_detectors(detectors, X, y)
    assert isinstance(results, pd.DataFrame)
    assert 'Model' in results.columns
    assert 'ROC-AUC' in results.columns
    assert len(results) == 2


if __name__ == '__main__':
    pytest.main([__file__, '-v'])