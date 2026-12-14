import pytest
import numpy as np
from src.drift.adaptation import (
    ShadowAdaptationManager,
    AdaptationAuditEntry
)

pytestmark = pytest.mark.unit

def test_shadow_adaptation_lifecycle():
    np.random.seed(42)
    manager = ShadowAdaptationManager(
        active_model_name="v1.0.0-baseline",
        min_buffer_samples=50,
        anomaly_shield_threshold=0.50
    )

    # 1. Register a drift alert
    manager.record_drift_alert({
        "detector": "ADWIN",
        "feature": "1_FIT_001_PV",
        "p_val": 0.001,
        "message": "Mean shift detected in flow sensor"
    })
    assert manager.state == "SHADOW_TRAINING"
    assert len(manager.audit_trail) == 1
    assert manager.audit_trail[0].action == "DRIFT_FLAGGED"

    # 2. Ingest normal stream samples
    normal_samples = np.random.normal(2.5, 0.1, size=(60, 4))
    for sample in normal_samples:
        accepted = manager.ingest_candidate_sample(sample, anomaly_score=0.20, is_ground_truth_attack=0)
        assert accepted is True

    assert len(manager.verified_buffer) == 60

    # 3. Anomaly Shielding: malicious/anomalous samples must be rejected
    rejected_by_score = manager.ingest_candidate_sample(
        np.array([10.0, 10.0, 10.0, 10.0]),
        anomaly_score=0.85,
        is_ground_truth_attack=0
    )
    assert rejected_by_score is False

    rejected_by_label = manager.ingest_candidate_sample(
        np.array([2.5, 0.1, 1.0, 0.5]),
        anomaly_score=0.15,
        is_ground_truth_attack=1
    )
    assert rejected_by_label is False
    assert len(manager.verified_buffer) == 60  # Buffer count unmodified

    # 4. Train shadow candidate
    stats = manager.train_shadow_candidate("v1.1.0-shadow")
    assert stats["n_samples"] == 60
    assert manager.state == "PENDING_APPROVAL"
    assert manager.shadow_candidate_name == "v1.1.0-shadow"

    # 5. Promotion requires explicit operator authorization
    with pytest.raises(ValueError):
        manager.approve_promotion(operator_id="", justification="Missing ID")

    with pytest.raises(ValueError):
        manager.approve_promotion(operator_id="ENG_01", justification="")

    # Operator approves promotion
    manager.approve_promotion(
        operator_id="CHIEF_ENG_KABRA",
        justification="Verified seasonal water temperature shift; false alarm rate normal"
    )
    assert manager.state == "PROMOTED"
    assert manager.active_model_name == "v1.1.0-shadow"
    assert manager.previous_active_backup == "v1.0.0-baseline"

    # 6. Test Rollback capability
    manager.rollback(
        operator_id="CHIEF_ENG_KABRA",
        reason="Elevated validation error detected post-promotion"
    )
    assert manager.state == "MONITORING"
    assert manager.active_model_name == "v1.0.0-baseline"

def test_shadow_adaptation_rejection():
    manager = ShadowAdaptationManager(min_buffer_samples=10)
    manager.record_drift_alert({"detector": "Page-Hinkley", "feature": "2_PIT_001_PV"})

    # Ingest enough normal samples
    for sample in np.random.normal(0, 1, size=(15, 3)):
        manager.ingest_candidate_sample(sample, anomaly_score=0.1)

    manager.train_shadow_candidate("v1.1.0-candidate")
    assert manager.state == "PENDING_APPROVAL"

    # Operator rejects candidate
    manager.reject_candidate(operator_id="OPERATOR_42", reason="Adversarial noise pattern suspected")
    assert manager.state == "MONITORING"
    assert manager.shadow_candidate_name is None
    assert len(manager.verified_buffer) == 0
