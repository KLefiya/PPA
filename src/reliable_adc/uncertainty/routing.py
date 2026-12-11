"""Three-way routing of wafers from conformal prediction sets.

- **auto** (自动): the set has exactly one class, which is reported without review.
- **assist** (辅助): 2..``max_assist`` classes; a reviewer picks from a short list.
- **manual** (人工): an empty set or more than ``max_assist`` classes; full review.

This follows the auto / assisted / manual split used in recent wafer-map work, with
conformal sets deciding the route instead of a tuned confidence cut-off.

Choose ``alpha`` below the model's error rate. With LAC and ``alpha`` above it, the
threshold keeps only classes with probability near 1, so a set holds at most one
class and the assist route never fires (seen on WM-811K at ``alpha = 0.05``).
"""

from __future__ import annotations

from typing import Any

import numpy as np

AUTO, ASSIST, MANUAL = 0, 1, 2
ROUTES = ("auto", "assist", "manual")


def route(sets: np.ndarray, max_assist: int = 3) -> np.ndarray:
    """Route code per sample from a boolean ``(N, K)`` set matrix."""
    if max_assist < 2:
        raise ValueError(f"max_assist must be at least 2, got {max_assist}")
    sizes = sets.sum(axis=1)
    out = np.full(len(sizes), MANUAL, dtype=np.int8)
    out[sizes == 1] = AUTO
    out[(sizes >= 2) & (sizes <= max_assist)] = ASSIST
    return out


def routing_metrics(sets: np.ndarray, y: np.ndarray, routes: np.ndarray) -> dict[str, Any]:
    """Share of each route, purity of the auto route, and recall of the assist short list."""
    y = np.asarray(y)
    covered = sets[np.arange(len(y)), y]
    out: dict[str, Any] = {"n": len(y)}
    for code, name in enumerate(ROUTES):
        out[f"{name}_share"] = float((routes == code).mean()) if len(y) else float("nan")
    auto = routes == AUTO
    assist = routes == ASSIST
    # a singleton set is correct exactly when it covers the label
    out["auto_purity"] = float(covered[auto].mean()) if auto.any() else float("nan")
    out["assist_hit_rate"] = float(covered[assist].mean()) if assist.any() else float("nan")
    return out
