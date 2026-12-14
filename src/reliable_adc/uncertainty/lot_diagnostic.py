"""Within-lot error clustering and the reach of random first-round reviews."""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln


def quantile_bins(values: np.ndarray, count: int) -> np.ndarray:
    """Assign ties to the same bin even when multiple quantiles coincide."""
    cuts = np.unique(np.quantile(values, np.arange(1, count) / count))
    return np.searchsorted(cuts, values, side="right")


def pairs(counts: np.ndarray) -> np.ndarray:
    return (counts * (counts - 1)).sum(axis=-1) // 2


def reachable(counts: np.ndarray, n: int, probes: int) -> float:
    """Expected errors outside the probes in lots with a probed error.

    Each erroneous wafer is unprobed with probability 1-m/N. Subtract
    the chance that all errors in that lot are unprobed. This is an
    optimistic ceiling for expansion after a confirmed error.
    """
    if not 0 <= probes <= n or n <= 0 or counts.sum() > n or np.any(counts < 0):
        raise ValueError("invalid error counts or probe budget")
    if probes in (0, n):
        return 0.0
    e = counts[counts > 1]
    log_miss = (
        gammaln(n - e + 1) - gammaln(n - e - probes + 1) + gammaln(n - probes + 1) - gammaln(n + 1)
    )
    return float(e @ np.maximum(0, 1 - probes / n - np.exp(log_miss)))


def randomise(
    errors: np.ndarray, lots: np.ndarray, strata: np.ndarray, repeats: int, seed: int
) -> tuple[dict[str, int], np.ndarray]:
    """Draw error positions uniformly within each stratum without replacement.

    Only strata spanning multiple lots and containing both outcomes can
    move an error. Batch draws to keep memory bounded and avoid a Python
    loop over draws for each small stratum.
    """
    if len(errors) == 0 or len(lots) != len(errors) or len(strata) != len(errors) or repeats < 1:
        raise ValueError("invalid inputs to permutation test")
    lot_ids, g = np.unique(lots, return_inverse=True)
    _, s, sizes = np.unique(strata, axis=0, return_inverse=True, return_counts=True)
    s = s.reshape(-1)
    errors = np.asarray(errors, dtype=bool)
    groups = np.split(s.argsort(kind="stable"), sizes.cumsum()[:-1])
    total = len(lot_ids)
    observed = np.bincount(g[errors], minlength=total)
    fixed = observed.copy()
    active = []
    for idx in groups:
        k = int(errors[idx].sum())
        if 0 < k < len(idx) and np.any(g[idx] != g[idx[0]]):
            np.subtract.at(fixed, g[idx[errors[idx]]], 1)
            active.append((g[idx], k))
    rng = np.random.default_rng(seed)
    draws = np.empty(repeats, dtype=np.int64)
    for start in range(0, repeats, 128):
        b = min(128, repeats - start)
        offsets = np.arange(b)[:, None] * total
        choices = []
        for ids, k in active:
            shuffled = rng.permuted(np.broadcast_to(ids, (b, len(ids))), axis=1)
            choices.append((shuffled[:, :k] + offsets).ravel())
        sampled = np.zeros((b, total), dtype=np.int64)
        if choices:
            sampled = np.bincount(np.concatenate(choices), minlength=b * total).reshape(b, total)
        draws[start : start + b] = pairs(sampled + fixed)
    return {
        "pairs": int(pairs(observed)),
        "movable_errors": int(observed.sum() - fixed.sum()),
        "errors": int(observed.sum()),
        "n": len(errors),
        "lots": total,
    }, draws
