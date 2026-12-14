"""Evaluation splits: random (S1), lot-grouped (S2) and official (S3).

* **S1 random:** stratified k-fold over wafers. Wafers of the same lot land on both
  sides, which is how most published WM-811K numbers are produced. Kept to measure
  how optimistic that protocol is.
* **S2 lot-grouped:** stratified *group* k-fold with lots as groups. No lot is ever
  in two of train / val / test.
* **S3 official:** the dataset's own train/test labels, with a validation set carved
  out of the official training lots.

Every split stores indices into a :class:`~reliable_adc.data.processed.WaferArrays`
file together with a fingerprint of that file's rows, so a split can never be
applied silently to a different version of the data.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedKFold

Scheme = Literal["random", "lot", "official"]
SCHEMES: tuple[Scheme, ...] = ("random", "lot", "official")
PARTS = ("train", "val", "test")


@dataclass(frozen=True)
class Split:
    """One train/val/test partition (indices into the arrays file)."""

    scheme: str
    fold: int
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def part(self, name: str) -> np.ndarray:
        if name not in PARTS:
            raise KeyError(name)
        return getattr(self, name)


def fingerprint(source_index: np.ndarray) -> str:
    """Identify a set of rows by the canonical indices they came from."""
    return hashlib.sha256(np.asarray(source_index, dtype=np.int64).tobytes()).hexdigest()[:16]


def _n_val_folds(val_frac: float) -> int:
    if not 0 < val_frac < 0.5:
        raise ValueError(f"val_frac must be in (0, 0.5), got {val_frac}")
    return max(2, round(1 / val_frac))


def _carve_val(
    pool: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None,
    val_frac: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Split ``pool`` into (train, val), by group when ``groups`` is given."""
    k = _n_val_folds(val_frac)
    if groups is None:
        splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        tr, va = next(splitter.split(pool, y[pool]))
    else:
        gsplitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        tr, va = next(gsplitter.split(pool, y[pool], groups[pool]))
    return np.sort(pool[tr]), np.sort(pool[va])


def random_splits(
    y: np.ndarray, n_folds: int = 5, val_frac: float = 0.1, seed: int = 0
) -> list[Split]:
    """S1: stratified k-fold over wafers, ignoring lots."""
    outer = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    splits = []
    for fold, (rest, test) in enumerate(outer.split(np.zeros(len(y)), y)):
        train, val = _carve_val(rest, y, None, val_frac, seed + 1 + fold)
        splits.append(Split("random", fold, train, val, np.sort(test)))
    return splits


def lot_splits(
    y: np.ndarray, lots: np.ndarray, n_folds: int = 5, val_frac: float = 0.1, seed: int = 0
) -> list[Split]:
    """S2: stratified group k-fold with lots as groups."""
    outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    splits = []
    for fold, (rest, test) in enumerate(outer.split(np.zeros(len(y)), y, lots)):
        train, val = _carve_val(rest, y, lots, val_frac, seed + 1 + fold)
        splits.append(Split("lot", fold, train, val, np.sort(test)))
    return splits


def official_split(
    y: np.ndarray,
    lots: np.ndarray,
    official: np.ndarray,
    val_frac: float = 0.1,
    seed: int = 0,
) -> list[Split]:
    """S3: official train/test, validation lots taken from the official train set."""
    pool = np.flatnonzero(official == "train")
    test = np.flatnonzero(official == "test")
    if len(pool) == 0 or len(test) == 0:
        raise ValueError("official split needs both 'train' and 'test' rows")
    train, val = _carve_val(pool, y, lots, val_frac, seed)
    return [Split("official", 0, train, val, test)]


def make_splits(
    scheme: Scheme,
    y: np.ndarray,
    lots: np.ndarray,
    official: np.ndarray,
    *,
    n_folds: int = 5,
    val_frac: float = 0.1,
    seed: int = 0,
) -> list[Split]:
    """Build all folds of one scheme."""
    if scheme == "random":
        return random_splits(y, n_folds, val_frac, seed)
    if scheme == "lot":
        return lot_splits(y, lots, n_folds, val_frac, seed)
    if scheme == "official":
        return official_split(y, lots, official, val_frac, seed)
    raise ValueError(f"unknown scheme {scheme!r}; choose from {SCHEMES}")


def check_split(split: Split, n_rows: int, lots: np.ndarray | None = None) -> None:
    """Raise if parts overlap, leave the valid range, or (given ``lots``) share a lot."""
    parts = {name: split.part(name) for name in PARTS}
    for name, idx in parts.items():
        if len(idx) == 0:
            raise ValueError(f"{split.scheme}/{split.fold}: {name} is empty")
        if idx.min() < 0 or idx.max() >= n_rows:
            raise ValueError(f"{split.scheme}/{split.fold}: {name} index out of range")
        if len(np.unique(idx)) != len(idx):
            raise ValueError(f"{split.scheme}/{split.fold}: {name} has repeated rows")
    for i, a in enumerate(PARTS):
        for b in PARTS[i + 1 :]:
            if np.intersect1d(parts[a], parts[b]).size:
                raise ValueError(f"{split.scheme}/{split.fold}: rows shared by {a} and {b}")
            if lots is not None:
                shared = np.intersect1d(lots[parts[a]], lots[parts[b]])
                if shared.size:
                    raise ValueError(
                        f"{split.scheme}/{split.fold}: {shared.size} lots shared by {a} and {b}"
                        f" (e.g. {shared[0]})"
                    )


def reserve_calibration(
    split: Split, lots: np.ndarray, seed: int = 0, *, components: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Split validation by lot before fitting anything, without using labels.

    The protocol seed is independent of the model seed, including for ensembles.
    """
    check_split(split, len(lots), lots)
    if components is not None:
        if components.shape != lots.shape or components.dtype.kind not in "iu":
            raise ValueError("expected one integer component per row")
        _, first, codes = np.unique(lots, return_index=True, return_inverse=True)
        if not np.array_equal(components, components[first[codes]]):
            raise ValueError("one lot spans multiple components")
        check_split(split, len(lots), components)
        lots = components
    val = split.val
    if np.unique(lots[val]).size < 2:
        raise ValueError("need at least two validation lots")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    dev, cal = next(splitter.split(val, groups=lots[val]))
    return np.sort(val[dev]), np.sort(val[cal])


def summarise(splits: Sequence[Split], y: np.ndarray, n_classes: int) -> list[dict[str, object]]:
    """Per fold and part: size and class counts."""
    rows = []
    for s in splits:
        for name in PARTS:
            idx = s.part(name)
            rows.append(
                {
                    "scheme": s.scheme,
                    "fold": s.fold,
                    "part": name,
                    "n": len(idx),
                    "class_counts": np.bincount(y[idx], minlength=n_classes).tolist(),
                }
            )
    return rows


def save_splits(splits: Sequence[Split], path: str | Path, data_fingerprint: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "scheme": np.asarray(splits[0].scheme),
        "n_folds": np.asarray(len(splits)),
        "fingerprint": np.asarray(data_fingerprint),
    }
    for s in splits:
        for name in PARTS:
            payload[f"fold{s.fold}_{name}"] = s.part(name).astype(np.int64)
    np.savez_compressed(path, **payload)  # type: ignore[arg-type]


def load_splits(path: str | Path, expected_fingerprint: str | None = None) -> list[Split]:
    """Load splits; refuse if they were made for different data rows."""
    with np.load(path, allow_pickle=False) as z:
        stored = str(z["fingerprint"])
        if expected_fingerprint is not None and stored != expected_fingerprint:
            raise ValueError(
                f"{path} was built for data {stored}, but the arrays are {expected_fingerprint}."
                " Rebuild the splits."
            )
        scheme = str(z["scheme"])
        return [
            Split(scheme, k, z[f"fold{k}_train"], z[f"fold{k}_val"], z[f"fold{k}_test"])
            for k in range(int(z["n_folds"]))
        ]
