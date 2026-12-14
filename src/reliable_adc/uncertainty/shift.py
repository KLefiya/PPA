"""Shift detection and few-label recalibration for a new batch of wafers.

When the new data differ from the calibration data, the post-hoc guarantees no
longer hold (M2 on the official split). Two practical responses:

- **Detect** the shift from model outputs alone, before review labels exist:
  black-box shift detection (BBSD, Rabanser et al., 2019), with a two-sample
  Kolmogorov-Smirnov test on each softmax dimension and a Bonferroni correction.
- **Recalibrate** on a small random sample of the new data that has been
  reviewed: refit selective thresholds and conformal sets. These are empirical
  held-out results. Lot dependence can persist even with individual sampling.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np
from scipy.stats import ks_2samp

from reliable_adc.uncertainty.conformal import calibrate, predict_sets, set_metrics
from reliable_adc.uncertainty.routing import route, routing_metrics
from reliable_adc.uncertainty.selective import evaluate_threshold, threshold_for_risk

# name -> start_fraction of the fixed-sequence bound (see threshold_for_risk)
BOUND_STARTS: dict[str, float] = {"bound": 0.25, "bound_half": 0.5}


def bbsd_pvalue(proba_ref: np.ndarray, proba_new: np.ndarray) -> float:
    """Bonferroni-corrected minimum KS p-value over softmax dimensions."""
    k = proba_ref.shape[1]
    pvals = [ks_2samp(proba_ref[:, c], proba_new[:, c]).pvalue for c in range(k)]
    return float(min(1.0, k * min(pvals)))


def detection_rate(
    proba_ref: np.ndarray,
    proba_pool: np.ndarray,
    batch_size: int,
    *,
    n_batches: int = 100,
    level: float = 0.05,
    seed: int = 0,
) -> float:
    """Share of random batches from ``proba_pool`` that BBSD flags at ``level``.

    On data from the reference distribution this is the false-alarm rate; on
    shifted data it is the detection power for batches of that size.
    """
    rng = np.random.default_rng(seed)
    n = len(proba_pool)
    if batch_size > n:
        return float("nan")
    hits = 0
    for _ in range(n_batches):
        idx = rng.choice(n, size=batch_size, replace=False)
        hits += bbsd_pvalue(proba_ref, proba_pool[idx]) < level
    return hits / n_batches


def few_label_recalibration(
    proba: np.ndarray,
    y: np.ndarray,
    n_labels: int,
    *,
    target_risk: float,
    alphas: tuple[float, ...],
    route_alpha: float,
    max_assist: int = 3,
    delta: float = 0.05,
    repeats: int = 20,
    seed: int = 0,
    groups: np.ndarray | None = None,
) -> dict[str, Any]:
    """Recalibrate on ``n_labels`` labelled wafers of the new data.

    Each repeat draws a labelled sample, fits the risk threshold (empirical, and
    with the ``delta`` bound at each start in :data:`BOUND_STARTS`) and conformal
    LAC thresholds on it, and evaluates on the remaining wafers. With ``groups``
    (lot ids), whole lots are drawn in random order until at least ``n_labels``
    wafers are labelled, and evaluation uses the other lots only. Lots are then the
    exchangeable units and wafers in a lot are dependent, so the Clopper-Pearson
    bound, which counts wafers as independent trials, would not hold: a few lots
    that are wholly misclassified are missed by most draws. With ``groups`` only the
    empirical threshold is fitted, and conformal coverage and the violation rate are
    measured on the held-out lots rather than guaranteed. Returns the mean
    and the 90th percentile over repeats, because a fab cares about the bad draws
    as much as the average.
    """
    if repeats < 1 or n_labels < 1:
        raise ValueError("need positive labels and repeats")
    rng = np.random.default_rng(seed)
    n = len(y)
    if n_labels >= n:
        raise ValueError(f"n_labels={n_labels} must be below the pool size {n}")
    conf, pred = proba.max(1), proba.argmax(1)
    correct = pred == y
    if groups is not None:
        if len(groups) != n:
            raise ValueError(f"groups has {len(groups)} entries for {n} wafers")
        uniq, group_of = np.unique(groups, return_inverse=True)
        sizes = np.bincount(group_of)
    rows: list[dict[str, float]] = []
    for _ in range(repeats):
        if groups is None:
            perm = rng.permutation(n)
            lab, rest = perm[:n_labels], perm[n_labels:]
        else:
            order = rng.permutation(len(uniq))
            k = int(np.searchsorted(np.cumsum(sizes[order]), n_labels)) + 1
            mask = np.isin(group_of, order[:k])
            lab, rest = np.flatnonzero(mask), np.flatnonzero(~mask)
            if len(rest) == 0:
                raise ValueError(f"n_labels={n_labels} leaves no lot to evaluate on")
        row: dict[str, float] = {"labelled": float(len(lab))}
        tests: list[tuple[str, float | None, float]] = [("emp", None, 0.25)]
        if groups is None:  # wafer-level bounds need independent wafers; see docstring
            tests += [(nm, delta, f) for nm, f in BOUND_STARTS.items()]
        for name, d, frac in tests:
            thr = threshold_for_risk(
                conf[lab], correct[lab], target_risk, delta=d, start_fraction=frac
            )
            res = evaluate_threshold(conf[rest], correct[rest], thr)
            row[f"{name}_cov"] = res["coverage"]
            row[f"{name}_risk"] = res["risk"]
            row[f"{name}_accepted"] = res["n_accepted"]
            row[f"{name}_errors"] = res["n_errors"]
        for alpha in alphas:
            q = calibrate(proba[lab], y[lab], alpha)
            sets = predict_sets(proba[rest], q)
            sm = set_metrics(sets, y[rest])
            tag = f"lac_a{round(alpha * 100):02d}"
            row[f"{tag}_cov"] = sm["coverage"]
            row[f"{tag}_size"] = sm["mean_size"]
            if alpha == route_alpha:
                rm = routing_metrics(sets, y[rest], route(sets, max_assist))
                row["auto_share"] = rm["auto_share"]
                row["auto_purity"] = rm["auto_purity"]
                row["assist_share"] = rm["assist_share"]
                row["manual_share"] = rm["manual_share"]
        rows.append(row)
    keys = rows[0].keys()
    out: dict[str, Any] = {
        "n_labels": n_labels,
        "sampling": "random" if groups is None else "lot",
        "repeats": repeats,
        "target_risk": target_risk,
    }
    for key in keys:
        values = np.array([row[key] for row in rows], dtype=float)
        valid = values[np.isfinite(values)]
        out[f"{key}_mean"] = float(valid.mean()) if valid.size else float("nan")
        out[f"{key}_p90"] = float(np.percentile(valid, 90)) if valid.size else float("nan")
    # A finite holdout exceedance is not a test of the population guarantee.
    limit = Fraction(str(target_risk))
    for name in ("emp", *(BOUND_STARTS if groups is None else ())):
        pairs = [
            (int(r[f"{name}_errors"]), int(r[f"{name}_accepted"]))
            for r in rows
            if r[f"{name}_accepted"] > 0
        ]
        out[f"{name}_nonempty"] = len(pairs)
        out[f"{name}_errors_total"] = sum(e for e, _ in pairs)
        out[f"{name}_accepted_total"] = sum(a for _, a in pairs)
        out[f"{name}_reject_all_rate"] = (repeats - len(pairs)) / repeats
        out[f"{name}_pooled_risk"] = (
            sum(e for e, _ in pairs) / sum(a for _, a in pairs) if pairs else float("nan")
        )
        violations = sum(e * limit.denominator > a * limit.numerator for e, a in pairs)
        out[f"{name}_violation_rate"] = violations / len(pairs) if pairs else float("nan")
    return out
