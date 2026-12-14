"""Dashboard service package for INDRA-IIoT."""
from src.dashboard.swat_service import SWaTDataService
from src.dashboard.wadi_service import WADIDataService

__all__ = ["SWaTDataService", "WADIDataService"]
