"""Selective prediction: accept confident predictions, send the rest to a human.

The fab view of the same trade-off: *coverage* is the share classified
automatically (1 - rejection rate) and *selective risk* is the error rate among
them (1 - purity).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import beta


def risk_coverage(conf: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coverage and selective risk at every distinct confidence threshold.

    Point ``i`` accepts all samples with confidence at least the ``i``-th highest
    distinct confidence, so ties are accepted or rejected together.
    """
    conf = np.asarray(conf, dtype=np.float64)
    errors = 1.0 - np.asarray(correct, dtype=np.float64)
    if len(conf) == 0:
        return np.empty(0), np.empty(0)
    order = np.argsort(-conf, kind="stable")
    c, e = conf[order], errors[order]
    cum_err = np.cumsum(e)
    # last index of each run of equal confidences
    ends = np.flatnonzero(np.r_[c[1:] != c[:-1], True])
    accepted = ends + 1
    return accepted / len(c), cum_err[ends] / accepted


def aurc(conf: np.ndarray, correct: np.ndarray) -> float:
    """Area under the risk-coverage curve (lower is better).

    Integrates the step curve from :func:`risk_coverage` over coverage in [0, 1].
    Without ties this equals the mean selective risk over the ``n`` acceptance
    sizes, the usual definition (Geifman et al., 2019).
    """
    cov, risk = risk_coverage(conf, correct)
    if len(cov) == 0:
        return float("nan")
    widths = np.diff(np.r_[0.0, cov])
    return float(np.sum(widths * risk))


def _risk_upper_bound(n_err: np.ndarray, n: np.ndarray, delta: float) -> np.ndarray:
    """One-sided Clopper-Pearson upper bound on the error rate."""
    ub = beta.ppf(1.0 - delta, n_err + 1, np.maximum(n - n_err, 1))
    return np.where(n_err >= n, 1.0, ub)


def threshold_for_risk(
    conf: np.ndarray,
    correct: np.ndarray,
    target_risk: float,
    *,
    delta: float | None = None,
) -> float:
    """Lowest confidence threshold whose selective risk stays within ``target_risk``.

    With ``delta=None`` the empirical risk on these (calibration) samples is used.
    With ``delta`` set, the Clopper-Pearson upper bound at level ``1 - delta`` must
    stay within the target instead, which is conservative but holds on new data
    from the same distribution with probability about ``1 - delta`` (not
    corrected for searching over thresholds). Returns ``inf`` (reject everything)
    when no threshold qualifies.
    """
    conf = np.asarray(conf, dtype=np.float64)
    cov, risk = risk_coverage(conf, correct)
    if len(cov) == 0:
        return float("inf")
    accepted = np.rint(cov * len(conf)).astype(int)
    bound = risk if delta is None else _risk_upper_bound(np.rint(risk * accepted), accepted, delta)
    ok = np.flatnonzero(bound <= target_risk + 1e-12)
    if len(ok) == 0:
        return float("inf")
    thresholds = np.sort(np.unique(conf))[::-1]
    return float(thresholds[ok.max()])


def evaluate_threshold(conf: np.ndarray, correct: np.ndarray, threshold: float) -> dict[str, Any]:
    """Coverage, selective risk and counts when accepting ``conf >= threshold``."""
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct, dtype=bool)
    accept = conf >= threshold
    n_acc = int(accept.sum())
    return {
        "threshold": float(threshold),
        "n": len(conf),
        "n_accepted": n_acc,
        "coverage": n_acc / len(conf) if len(conf) else float("nan"),
        "risk": float(1.0 - correct[accept].mean()) if n_acc else float("nan"),
    }
