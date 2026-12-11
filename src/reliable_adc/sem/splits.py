"""Evaluation splits for Carinthia.

* **Closed set:** classes 1, 3, 4 and 6 (55 to 4,008 images each) are classified.
* **Rare classes as novel defects:** classes 2 and 5 have 8 and 4 images. Too few to
  train or even to evaluate a classifier on, but they are exactly what a fab sees
  when a new failure mode appears. They are never trained on and are always in the
  test pool, where the reliability layer must route them to a human.
* **Folds:** stratified *grouped* 5-fold over the closed set, with near-duplicate
  groups as groups; a validation slice for early stopping and calibration is carved
  by group from each training part.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

CLOSED_LABELS = (1, 3, 4, 6)
NOVEL_LABELS = (2, 5)


def closed_index(labels: np.ndarray) -> np.ndarray:
    """Map published labels to 0..3 for the closed set; novel labels become -1."""
    lut = {lab: i for i, lab in enumerate(CLOSED_LABELS)}
    return np.array([lut.get(int(v), -1) for v in labels])


@dataclass(frozen=True)
class Fold:
    fold: int
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray  # closed-set test images
    novel: np.ndarray  # all rare-class images; always test-only


def fingerprint(names: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(names).encode()).hexdigest()[:16]


def make_folds(
    labels: np.ndarray, groups: np.ndarray, n_folds: int = 5, val_frac: float = 0.15, seed: int = 0
) -> list[Fold]:
    labels = np.asarray(labels)
    y = closed_index(labels)
    closed = np.flatnonzero(y >= 0)
    novel = np.flatnonzero(y < 0)
    outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = []
    for k, (tr, te) in enumerate(outer.split(closed, y[closed], groups[closed])):
        pool = closed[tr]
        inner = StratifiedGroupKFold(
            n_splits=max(2, round(1 / val_frac)), shuffle=True, random_state=seed + 1 + k
        )
        fit, val = next(inner.split(pool, y[pool], groups[pool]))
        folds.append(Fold(k, np.sort(pool[fit]), np.sort(pool[val]), np.sort(closed[te]), novel))
    return folds


def check_disjoint(fold: Fold, groups: np.ndarray) -> None:
    """Raise if an image appears in two parts, or a group in two closed-set parts.

    Novel images are only checked for index overlap: a rare-class image that looks
    like a closed-set image is reported by the prepare script, not split away.
    """
    parts = [fold.train, fold.val, fold.test, fold.novel]
    names = ("train", "val", "test", "novel")
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            if np.intersect1d(parts[i], parts[j]).size:
                raise ValueError(f"fold {fold.fold}: {names[i]} and {names[j]} share images")
            if j < 3 and np.intersect1d(groups[parts[i]], groups[parts[j]]).size:
                raise ValueError(f"fold {fold.fold}: {names[i]} and {names[j]} share a group")
