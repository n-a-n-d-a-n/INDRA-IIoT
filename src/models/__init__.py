"""Models module for INDRA-IIoT anomaly detection."""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# Ensure torch is imported before sklearn on Windows to prevent DLL initialization collision
try:
    import torch
    from src.models.autoencoder import AutoencoderDetector
except (ImportError, OSError) as e:
    logger.warning("AutoencoderDetector is unavailable (PyTorch DLL/load error: %s)", e)
    AutoencoderDetector = None

from src.models.base import BaseAnomalyDetector, ModelRegistry
from src.models.isolation_forest import IsolationForestDetector
from src.models.dbscan import DBSCANDetector
from src.models.gmm import GMMDetector

# Ensure all models are registered
# (importing them above triggers registration)

__all__ = [
    "BaseAnomalyDetector",
    "ModelRegistry",
    "IsolationForestDetector",
    "DBSCANDetector",
    "GMMDetector",
    "AutoencoderDetector",
]