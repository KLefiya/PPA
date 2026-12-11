"""Shift detection and few-label recalibration for a new batch of wafers.

When the new data differ from the calibration data, the post-hoc guarantees no
longer hold (M2 on the official split). Two practical responses:

- **Detect** the shift from model outputs alone, before review labels exist:
  black-box shift detection (BBSD, Rabanser et al., 2019), with a two-sample
  Kolmogorov-Smirnov test on each softmax dimension and a Bonferroni correction.
- **Recalibrate** on a small random sample of the new data that has been
  reviewed: refit selective thresholds and conformal sets on those labels only.
  The labelled sample is exchangeable with the rest of the new data, so the
  guarantees come back; the question is how many labels make them useful.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import ks_2samp

from reliable_adc.uncertainty.conformal import calibrate, predict_sets, set_metrics
from reliable_adc.uncertainty.routing import route, routing_metrics
from reliable_adc.uncertainty.selective import evaluate_threshold, threshold_for_risk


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
) -> dict[str, Any]:
    """Recalibrate on ``n_labels`` random labelled wafers of the new data.

    Each repeat draws a labelled sample, fits the risk threshold (empirical and
    with the ``delta`` bound) and conformal LAC thresholds on it, and evaluates on
    the remaining wafers. Returns the mean and the 90th percentile over repeats,
    because a fab cares about the bad draws as much as the average.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    if n_labels >= n:
        raise ValueError(f"n_labels={n_labels} must be below the pool size {n}")
    conf, pred = proba.max(1), proba.argmax(1)
    correct = pred == y
    rows: list[dict[str, float]] = []
    for _ in range(repeats):
        perm = rng.permutation(n)
        lab, rest = perm[:n_labels], perm[n_labels:]
        row: dict[str, float] = {}
        for name, d in (("emp", None), ("bound", delta)):
            thr = threshold_for_risk(conf[lab], correct[lab], target_risk, delta=d)
            res = evaluate_threshold(conf[rest], correct[rest], thr)
            row[f"{name}_cov"] = res["coverage"]
            row[f"{name}_risk"] = res["risk"] if res["n_accepted"] else 0.0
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
    out: dict[str, Any] = {"n_labels": n_labels, "repeats": repeats, "target_risk": target_risk}
    for key in keys:
        values = np.array([row[key] for row in rows], dtype=float)
        out[f"{key}_mean"] = float(np.nanmean(values))
        out[f"{key}_p90"] = float(np.nanpercentile(values, 90))
    # share of draws whose realised risk broke the target (what delta controls)
    for name in ("emp", "bound"):
        risks = np.array([row[f"{name}_risk"] for row in rows])
        out[f"{name}_violation_rate"] = float((risks > target_risk).mean())
    return out
