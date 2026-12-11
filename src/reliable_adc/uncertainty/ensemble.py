"""Deep ensembles from independently trained runs (Lakshminarayanan et al., 2017).

Members differ only in their random seed. The ensemble predicts the mean of the
members' softmax outputs; it is stored as logits (the log of that mean), so every
post-hoc method that reads ``logits.npz`` treats it like a single model.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

_SEED = re.compile(r"^(?P<base>.+)_s(?P<seed>\d+)$")


def mean_proba_logits(member_logits: Sequence[np.ndarray]) -> np.ndarray:
    """Log of the average softmax over members, shape ``(n, k)``."""
    if not member_logits:
        raise ValueError("an ensemble needs at least one member")
    stacked = np.stack([np.asarray(m, dtype=np.float64) for m in member_logits])
    shifted = stacked - stacked.max(axis=2, keepdims=True)
    proba = np.exp(shifted)
    proba /= proba.sum(axis=2, keepdims=True)
    return np.log(np.maximum(proba.mean(axis=0), 1e-300))


def member_disagreement(member_logits: Sequence[np.ndarray]) -> np.ndarray:
    """Share of members whose top class differs from the ensemble's, per sample."""
    stacked = np.stack([np.asarray(m) for m in member_logits])
    ens = mean_proba_logits(member_logits).argmax(1)
    return (stacked.argmax(2) != ens[None, :]).mean(axis=0)


def split_seed(run_name: str) -> tuple[str, int] | None:
    """``official_f0_ce_s3`` -> ``("official_f0_ce", 3)``; ``None`` without a seed suffix."""
    m = _SEED.match(run_name)
    return (m["base"], int(m["seed"])) if m else None
