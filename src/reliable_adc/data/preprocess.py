"""Bring variable-size wafer maps to a fixed square size.

Wafer maps are categorical (0 = no die, 1 = pass, 2 = fail), so every resize here is
nearest-neighbour: interpolation would invent values such as 1.5 that mean nothing.

Two strategies are compared in the experiments:

* ``"stretch"`` resizes height and width independently to ``size x size``. It uses
  the whole canvas but distorts non-square die layouts.
* ``"pad"`` scales the longer side to ``size``, keeps the aspect ratio and centres
  the result on a canvas of zeros ("no die"). Geometry is preserved, at the cost of
  resolution on elongated maps.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

Strategy = Literal["stretch", "pad"]
STRATEGIES: tuple[Strategy, ...] = ("stretch", "pad")


def _nearest_indices(src: int, dst: int) -> np.ndarray:
    """Source index sampled by each of ``dst`` output pixels (pixel-centre aligned)."""
    idx = np.floor((np.arange(dst) + 0.5) * src / dst).astype(np.int64)
    return np.clip(idx, 0, src - 1)


def resize_nearest(wafer: np.ndarray, height: int, width: int) -> np.ndarray:
    """Nearest-neighbour resize of a 2-D map to ``(height, width)``."""
    if wafer.ndim != 2 or 0 in wafer.shape:
        raise ValueError(f"expected a non-empty 2-D map, got shape {wafer.shape}")
    if height < 1 or width < 1:
        raise ValueError("output size must be positive")
    rows = _nearest_indices(wafer.shape[0], height)
    cols = _nearest_indices(wafer.shape[1], width)
    return wafer[np.ix_(rows, cols)]


def resize_pad(wafer: np.ndarray, size: int) -> np.ndarray:
    """Aspect-preserving nearest resize, centred on a ``size x size`` zero canvas."""
    h, w = wafer.shape
    scale = size / max(h, w)
    new_h = min(size, max(1, round(h * scale)))
    new_w = min(size, max(1, round(w * scale)))
    resized = resize_nearest(wafer, new_h, new_w)
    canvas = np.zeros((size, size), dtype=wafer.dtype)
    top = (size - new_h) // 2
    left = (size - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas


def resize(wafer: np.ndarray, size: int, strategy: Strategy) -> np.ndarray:
    """Resize one map with the named strategy."""
    if strategy == "stretch":
        return resize_nearest(wafer, size, size)
    if strategy == "pad":
        return resize_pad(wafer, size)
    raise ValueError(f"unknown resize strategy {strategy!r}; choose from {STRATEGIES}")


def resize_all(maps: Sequence[np.ndarray], size: int, strategy: Strategy) -> np.ndarray:
    """Resize a list of maps into one ``(N, size, size)`` ``uint8`` array."""
    out = np.empty((len(maps), size, size), dtype=np.uint8)
    for i, wafer in enumerate(maps):
        out[i] = resize(wafer, size, strategy)
    return out


def die_counts(maps: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Number of dies and of failing dies per map, measured on the original grid."""
    dies = np.fromiter((int((m > 0).sum()) for m in maps), dtype=np.int32, count=len(maps))
    fails = np.fromiter((int((m == 2).sum()) for m in maps), dtype=np.int32, count=len(maps))
    return dies, fails
