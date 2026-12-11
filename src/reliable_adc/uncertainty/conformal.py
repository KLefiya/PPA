"""Split conformal prediction sets: LAC and APS, marginal or class-conditional.

Given a calibration set exchangeable with the test data, the sets contain the true
class with probability at least ``1 - alpha`` (marginally, or per class for the
class-conditional "Mondrian" variant). Lot shift breaks exchangeability, which is
what M2 measures.

- LAC (least ambiguous classifier, Sadinle et al., 2019): score ``1 - p_y``.
- APS (adaptive prediction sets, Romano et al., 2020): score = total probability of
  the classes ranked at or above ``y``. Non-randomised here, so sets are
  deterministic and slightly conservative.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

Score = Literal["lac", "aps"]


def _aps_matrix(proba: np.ndarray) -> np.ndarray:
    """APS score of every class: cumulative mass of the classes ranked at or above it."""
    order = np.argsort(-proba, axis=1, kind="stable")
    cum = np.cumsum(np.take_along_axis(proba, order, axis=1), axis=1)
    out = np.empty_like(cum)
    np.put_along_axis(out, order, cum, axis=1)
    return out


def score_matrix(proba: np.ndarray, score: Score) -> np.ndarray:
    """Nonconformity score of every (sample, class) pair; lower = more plausible."""
    proba = np.asarray(proba, dtype=np.float64)
    if score == "lac":
        return 1.0 - proba
    if score == "aps":
        return _aps_matrix(proba)
    raise ValueError(f"unknown score {score!r}")


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The ``ceil((n + 1)(1 - alpha)) / n`` empirical quantile; ``inf`` if n is too small."""
    n = len(scores)
    if n == 0:
        return float("inf")
    rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    if rank > n:
        return float("inf")
    return float(np.sort(scores)[rank - 1])


def calibrate(
    proba: np.ndarray,
    y: np.ndarray,
    alpha: float,
    *,
    score: Score = "lac",
    class_conditional: bool = False,
) -> np.ndarray:
    """Per-class score thresholds (all equal unless ``class_conditional``).

    A class absent from the calibration set gets ``inf`` under the class-conditional
    variant, so it is always included rather than never.
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    y = np.asarray(y)
    k = proba.shape[1]
    true_scores = score_matrix(proba, score)[np.arange(len(y)), y]
    if not class_conditional:
        return np.full(k, conformal_quantile(true_scores, alpha))
    return np.array([conformal_quantile(true_scores[y == c], alpha) for c in range(k)])


def predict_sets(proba: np.ndarray, thresholds: np.ndarray, *, score: Score = "lac") -> np.ndarray:
    """Boolean ``(N, K)`` membership: class ``c`` is in if its score <= ``thresholds[c]``."""
    return score_matrix(proba, score) <= np.asarray(thresholds)[None, :]


def set_metrics(sets: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Coverage, size and per-class coverage of prediction sets."""
    y = np.asarray(y)
    k = sets.shape[1]
    covered = sets[np.arange(len(y)), y]
    sizes = sets.sum(axis=1)
    per_class = {}
    for c in range(k):
        mask = y == c
        per_class[c] = float(covered[mask].mean()) if mask.any() else None
    return {
        "n": len(y),
        "coverage": float(covered.mean()),
        "mean_size": float(sizes.mean()),
        "singleton_rate": float((sizes == 1).mean()),
        "empty_rate": float((sizes == 0).mean()),
        "size_counts": np.bincount(sizes, minlength=k + 1).tolist(),
        "per_class_coverage": per_class,
        "min_class_coverage": min(v for v in per_class.values() if v is not None),
    }
