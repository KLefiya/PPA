"""Exact-duplicate audit for labelled wafer maps.

Identical maps can appear more than once in WM-811K, including across the official
train/test split and occasionally with different labels. Two wafers with the same
map are not necessarily an error (a perfect wafer of a common product looks like
every other perfect wafer of that product), so the default policy only removes what
would bias evaluation:

* groups whose copies carry **conflicting labels** are dropped entirely, because
  there is no way to know which label is right;
* in groups that span the official split, the **test copies are dropped**, so that
  the official test set never contains a map seen during training.

Duplicates within one split are kept and reported.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np


def map_digest(wafer: np.ndarray) -> str:
    """Hash of a map's shape and contents."""
    h = hashlib.blake2b(digest_size=16)
    h.update(np.asarray(wafer.shape, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(wafer, dtype=np.uint8).tobytes())
    return h.hexdigest()


@dataclass
class DedupReport:
    """What the audit found and which rows it removes (indices into the input)."""

    n_input: int
    n_groups: int = 0
    n_rows_in_groups: int = 0
    conflicting_groups: list[list[int]] = field(default_factory=list)
    cross_split_groups: list[list[int]] = field(default_factory=list)
    drop: list[int] = field(default_factory=list)

    def keep_mask(self) -> np.ndarray:
        mask = np.ones(self.n_input, dtype=bool)
        mask[self.drop] = False
        return mask

    def to_dict(self) -> dict[str, object]:
        return {
            "n_input": self.n_input,
            "duplicate_groups": self.n_groups,
            "rows_in_duplicate_groups": self.n_rows_in_groups,
            "conflicting_label_groups": len(self.conflicting_groups),
            "cross_split_groups": len(self.cross_split_groups),
            "rows_dropped": len(self.drop),
            "conflicting_examples": self.conflicting_groups[:20],
            "cross_split_examples": self.cross_split_groups[:20],
        }


def find_duplicates(
    maps: Sequence[np.ndarray], labels: np.ndarray, splits: np.ndarray
) -> DedupReport:
    """Group identical maps and decide which rows to drop (see module docstring)."""
    if not len(maps) == len(labels) == len(splits):
        raise ValueError("maps, labels and splits must have the same length")
    groups: dict[str, list[int]] = defaultdict(list)
    for i, wafer in enumerate(maps):
        groups[map_digest(wafer)].append(i)

    report = DedupReport(n_input=len(maps))
    drop: set[int] = set()
    for members in groups.values():
        if len(members) < 2:
            continue
        report.n_groups += 1
        report.n_rows_in_groups += len(members)
        if len(set(labels[members].tolist())) > 1:
            report.conflicting_groups.append(members)
            drop.update(members)
            continue
        group_splits = set(splits[members].tolist())
        if {"train", "test"} <= group_splits:
            report.cross_split_groups.append(members)
            drop.update(i for i in members if splits[i] == "test")
    report.drop = sorted(drop)
    return report
