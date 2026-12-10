"""Classification and calibration metrics, with lot-level bootstrap intervals.

Probabilities are ``(N, K)`` arrays whose rows sum to one; labels are integers in
``[0, K)``. Confidence intervals resample whole lots, not wafers, because wafers of a
lot are correlated and a wafer-level bootstrap would make intervals too narrow.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

_EPS = 1e-12


def macro_f1(y: np.ndarray, pred: np.ndarray, n_classes: int) -> float:
    return float(f1_score(y, pred, labels=np.arange(n_classes), average="macro", zero_division=0))


def per_class_recall(y: np.ndarray, pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Recall per class (NaN for classes absent from ``y``)."""
    cm = confusion_matrix(y, pred, labels=np.arange(n_classes))
    support = cm.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(support > 0, np.diag(cm) / support, np.nan)


def nll(y: np.ndarray, proba: np.ndarray) -> float:
    """Mean negative log-likelihood of the true class."""
    return float(-np.mean(np.log(np.clip(proba[np.arange(len(y)), y], _EPS, 1.0))))


def brier(y: np.ndarray, proba: np.ndarray) -> float:
    """Multiclass Brier score (sum over classes, mean over samples)."""
    onehot = np.zeros_like(proba)
    onehot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def ece(y: np.ndarray, proba: np.ndarray, n_bins: int = 15) -> float:
    """Top-label expected calibration error with equal-width confidence bins."""
    conf = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            total += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(total)


def classification_report(
    y: np.ndarray, proba: np.ndarray, class_names: Sequence[str]
) -> dict[str, Any]:
    """All point metrics used in M1 for one set of predictions."""
    k = len(class_names)
    if proba.shape != (len(y), k):
        raise ValueError(f"proba has shape {proba.shape}, expected {(len(y), k)}")
    pred = proba.argmax(axis=1)
    recall = per_class_recall(y, pred, k)
    return {
        "n": len(y),
        "accuracy": float((pred == y).mean()),
        "macro_f1": macro_f1(y, pred, k),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "nll": nll(y, proba),
        "brier": brier(y, proba),
        "ece": ece(y, proba),
        "per_class_recall": {
            c: (None if np.isnan(r) else float(r)) for c, r in zip(class_names, recall, strict=True)
        },
        "confusion_matrix": confusion_matrix(y, pred, labels=np.arange(k)).tolist(),
    }


def lot_bootstrap_ci(
    metric: Callable[[np.ndarray], float],
    lots: np.ndarray,
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Point estimate and percentile CI of ``metric(idx)`` resampling whole lots.

    ``metric`` receives an index array into the evaluation set (rows may repeat).
    """
    unique, inverse = np.unique(lots, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(unique))]
    rng = np.random.default_rng(seed)
    point = metric(np.arange(len(lots)))
    stats = np.empty(n_boot)
    for b in range(n_boot):
        chosen = rng.integers(0, len(unique), len(unique))
        stats[b] = metric(np.concatenate([members[g] for g in chosen]))
    lo, hi = np.nanquantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)
