"""YAML experiment configs with dotted command-line overrides.

A config is a plain nested dict loaded from YAML. Configs may inherit from another
file with a top-level ``base:`` key (path relative to the child file), and any value
can be overridden from the command line with ``key.subkey=value``. Override values are
parsed as YAML, so ``train.lr=3e-4`` gives a float and ``model.pretrained=false`` a bool.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml

Config = dict[str, Any]


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Config:
    """Return a new dict with ``override`` merged recursively into ``base``."""
    merged: Config = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> Config:
    """Load a YAML config, resolve ``base:`` inheritance and apply overrides."""
    path = Path(path)
    with path.open() as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: top level of a config must be a mapping")
    base = cfg.pop("base", None)
    if base is not None:
        cfg = deep_merge(load_config(path.parent / base), cfg)
    return apply_overrides(cfg, overrides)


def apply_overrides(cfg: Mapping[str, Any], overrides: Iterable[str]) -> Config:
    """Apply ``a.b.c=value`` overrides. Unknown keys are created."""
    out: Config = copy.deepcopy(dict(cfg))
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must look like key=value, got {item!r}")
        dotted, raw = item.split("=", 1)
        keys = dotted.strip().split(".")
        if not all(keys):
            raise ValueError(f"empty key in override {item!r}")
        node = out
        for key in keys[:-1]:
            child = node.setdefault(key, {})
            if not isinstance(child, dict):
                raise ValueError(f"cannot set {dotted!r}: {key!r} is not a mapping")
            node = child
        node[keys[-1]] = _parse_value(raw)
    return out


def _parse_value(raw: str) -> Any:
    """Parse an override value as YAML, also accepting ``1e-4``-style floats.

    PyYAML follows YAML 1.1, which reads ``3e-4`` (no decimal point) as a string.
    Only *plain* (unquoted, untagged) scalars get the float fallback, so an explicit
    string such as ``name="3e-4"`` or ``name=!!str 00123`` stays a string.
    """
    value = yaml.safe_load(raw)
    if isinstance(value, str) and _is_plain_untagged_scalar(raw):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def _is_plain_untagged_scalar(raw: str) -> bool:
    node = yaml.compose(raw)
    return (
        isinstance(node, yaml.ScalarNode)
        and node.style is None
        and not raw.lstrip().startswith("!")
    )


def config_hash(cfg: Mapping[str, Any], length: int = 8) -> str:
    """Short stable hash of a config, used to name run directories."""
    payload = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(payload).hexdigest()[:length]


def save_config(cfg: Mapping[str, Any], path: str | Path) -> None:
    """Write the fully resolved config next to a run's outputs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        yaml.safe_dump(dict(cfg), f, sort_keys=False)
