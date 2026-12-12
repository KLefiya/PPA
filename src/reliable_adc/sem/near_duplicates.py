"""Group near-identical images so they never straddle a train/test boundary.

Carinthia publishes no wafer, lot or tool identifiers, so the usual group split is
impossible. Re-imaged sites and neighbouring defects can still look almost the same;
a difference hash (dHash) with a small Hamming radius finds them, and connected
components of the "near-duplicate" graph become the groups of a grouped k-fold.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np


def dhash(image: np.ndarray, size: int = 8) -> np.ndarray:
    """``size*size`` bits: sign of horizontal gradients of a ``(size, size+1)`` thumbnail."""
    small = cv2.resize(image, (size + 1, size), interpolation=cv2.INTER_AREA).astype(np.int16)
    return (small[:, 1:] > small[:, :-1]).ravel()


def hamming_matrix(bits: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances of an ``(n, b)`` boolean array."""
    b = bits.astype(np.int32)
    return b.sum(1)[:, None] + b.sum(1)[None, :] - 2 * (b @ b.T)


def group_near_duplicates(
    images: Sequence[np.ndarray], radius: int = 8, hash_size: int = 16
) -> np.ndarray:
    """Group id per image; images within ``radius`` bits (transitively) share a group.

    SEM review images are dominated by similar backgrounds, so a coarse 8x8 hash would
    chain unrelated images into one giant component; 16x16 (256 bits) with a radius of
    8 bits (about 3%) is the default. The prepare script reports the largest group so
    over-merging is visible.
    """
    bits = np.stack([dhash(im, hash_size) for im in images])
    return groups_from_bits(bits, radius)


def groups_from_bits(bits: np.ndarray, radius: int) -> np.ndarray:
    """Groups from precomputed dHash bits (the prepare script stores them)."""
    close = hamming_matrix(bits) <= radius
    parent = np.arange(len(bits))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    for i, j in zip(*np.nonzero(np.triu(close, k=1)), strict=True):
        ri, rj = find(int(i)), find(int(j))
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    roots = np.array([find(i) for i in range(len(bits))])
    _, groups = np.unique(roots, return_inverse=True)
    return groups
