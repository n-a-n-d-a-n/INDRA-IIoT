"""Configuration loading utilities.

INDRA-IIoT uses YAML configuration files so that experimental parameters
(dataset settings, feature windows, model hyperparameters, etc.) are never
hard-coded inside the source. A config is just a nested dict with attribute
access convenience, plus provenance (which file(s) it was built from) so
experiment logging can record exactly what was used.
"""
from __future__ import annotations

import copy
import io
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import yaml


class ConfigDict(dict):
    """A dict that also allows attribute-style access, recursively.

    This is intentionally minimal (no schema validation library dependency)
    since the project's dependency budget should stay small.
    """

    def __getattr__(self, item: str) -> Any:
        try:
            value = self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc
        if isinstance(value, dict) and not isinstance(value, ConfigDict):
            value = ConfigDict(value)
            self[item] = value
        return value

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def get_path(self, dotted_key: str, default: Any = None) -> Any:
        """Access a nested value with dotted notation, e.g. 'models.gmm.n_components'."""
        node: Any = self
        for part in dotted_key.split("."):
            if isinstance(node, dict) and part in node:
                node = node[part]
            else:
                return default
        return node


def _to_config_dict(obj: Any) -> Any:
    if isinstance(obj, dict):
        return ConfigDict({k: _to_config_dict(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_config_dict(v) for v in obj]
    return obj


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge `override` on top of `base`, returning a new dict."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


@dataclass
class LoadedConfig:
    data: ConfigDict
    sources: list = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(dict(self.data))

    def get_path(self, dotted_key: str, default: Any = None) -> Any:
        return self.data.get_path(dotted_key, default)

    def __getattr__(self, item: str) -> Any:
        # Delegate attribute access to the underlying ConfigDict for convenience,
        # e.g. cfg.dataset.name instead of cfg.data.dataset.name.
        return getattr(self.data, item)

    def dump_yaml(self) -> str:
        buf = io.StringIO()
        yaml.safe_dump(dict(self.data), buf, sort_keys=False)
        return buf.getvalue()


def load_config(*paths: str, overrides: Optional[Dict[str, Any]] = None) -> LoadedConfig:
    """Load one or more YAML files, merging later files/overrides on top of earlier ones.

    Typical usage:
        cfg = load_config("configs/default.yaml", "configs/synthetic.yaml")
    The result is layered: configs/default.yaml provides the base values and
    each subsequent file only needs to specify what it changes.
    """
    merged: Dict[str, Any] = {}
    sources = []
    for path in paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Config file not found: {path}")
        with open(path, "r") as f:
            content = yaml.safe_load(f) or {}
        merged = _deep_merge(merged, content)
        sources.append(os.path.abspath(path))

    if overrides:
        merged = _deep_merge(merged, overrides)

    return LoadedConfig(data=_to_config_dict(merged), sources=sources)
