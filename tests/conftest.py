"""Pytest configuration and session-level fixtures.

Windows DLL safety: PyTorch must load c10.dll before scipy/sklearn initializes OpenMP/BLAS
to avoid WinError 1114.
"""
try:
    import torch
except Exception:
    pass
