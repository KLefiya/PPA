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
    min_accepted: int | None = None,
    start_fraction: float = 0.25,
    n_tests: int = 50,
    pilot_conf: np.ndarray | None = None,
) -> float:
    """Lowest confidence threshold whose selective risk stays within ``target_risk``.

    ``delta=None``: the empirical selective risk on these (calibration) samples
    must stay within the target. No guarantee on new data; this is the usual
    plug-in rule.

    ``delta`` set: fixed-sequence testing (Learn-then-Test, Angelopoulos et al.,
    2021). An independent development pilot chooses an ordered grid.
    Without pilot_conf, reserve 15% for that purpose. min_accepted is
    the planned initial count on the remaining sample. Test those rows using
    one-sided Clopper-Pearson bounds, stopping on the first failure. Under
    i.i.d. sampling with a frozen model this controls the probability of
    choosing a rule with excessive population risk at delta given the pilot.
    No such claim is made for dependent wafers, shift or validation reuse.

    Returns ``inf`` (reject everything) when no threshold qualifies.
    """
    conf = np.asarray(conf, dtype=np.float64)
    if conf.ndim != 1 or np.shape(correct) != conf.shape or not np.isfinite(conf).all():
        raise ValueError("need aligned finite confidence scores and correctness")
    if not 0 <= target_risk < 1:
        raise ValueError("target_risk must be in [0, 1)")
    if len(conf) == 0:
        return float("inf")
    if delta is None:
        _, risk = risk_coverage(conf, correct)
        thresholds = np.unique(conf)[::-1]
        ok = np.flatnonzero(risk <= target_risk + 1e-12)
        return float(thresholds[ok[-1]]) if len(ok) else float("inf")

    if not 0 < delta < 1 or n_tests < 1:
        raise ValueError("invalid delta or n_tests")
    if target_risk <= 0:
        return float("inf")  # no finite sample certifies zero population risk
    if min_accepted is None:
        # zero errors in n samples gives the bound 1 - delta ** (1 / n)
        if not 0 < start_fraction <= 1:
            raise ValueError(f"start_fraction must be in (0, 1], got {start_fraction}")
        min_accepted = int(np.ceil(np.log(delta) / np.log1p(-target_risk * start_fraction)))
    if min_accepted < 1:
        raise ValueError("min_accepted must be positive")
    if pilot_conf is None:
        n_pilot = max(1, int(len(conf) * 0.15))
        perm = np.random.default_rng(0).permutation(len(conf))
        pilot_conf, check = conf[perm[:n_pilot]], perm[n_pilot:]
    else:
        if pilot_conf.ndim != 1 or not len(pilot_conf) or not np.isfinite(pilot_conf).all():
            raise ValueError("need finite pilot scores")
        check = np.arange(len(conf))
    n = len(check)
    if n < min_accepted:
        return float("inf")
    q = np.linspace(1 - min_accepted / n, 0, n_tests)
    thresholds = np.unique(np.quantile(pilot_conf, q))[::-1]
    order = check[np.argsort(-conf[check])]
    accepted = np.searchsorted(-conf[order], -thresholds, side="right")
    cumulative = np.r_[0, np.cumsum(~np.asarray(correct, dtype=bool)[order])]
    bound = _risk_upper_bound(cumulative[accepted], accepted, delta)
    chosen = float("inf")
    for i in range(len(thresholds)):
        if bound[i] > target_risk:
            break
        chosen = float(thresholds[i])
    return chosen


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
        "n_errors": int((~correct[accept]).sum()),
        "risk": float((~correct[accept]).mean()) if n_acc else float("nan"),
    }
