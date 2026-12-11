"""Label shift: the class mix changes, the look of each class does not.

Under label shift ``p(x | y)`` stays fixed while ``p(y)`` moves. On WM-811K the
official test set is 93% ``none`` against 68% in official training, so a model
trained on the training mix over-predicts defects. The new class prior can be
estimated from *unlabelled* outputs on the new data, then used to

- reweight probabilities: ``p'(y | x) ∝ w_y p(y | x)`` with ``w = π_new / π_train``;
- reweight calibration data for thresholds and conformal sets.

Estimators:

- EM (Saerens et al., 2002): fixed point of "prior = mean adjusted posterior".
  Needs calibrated probabilities (Alexandari et al., 2020), so feed it
  temperature-scaled outputs.
- BBSE (Lipton et al., 2018): solve ``C w = μ``, where ``C`` is the joint
  confusion matrix of hard predictions on held-out labelled data and ``μ`` is the
  predicted-class histogram on the new data.

Conformal sets under label shift follow Podkopaev and Ramdas (2021): calibration
scores are weighted by ``w_y`` and the test point's own weight ``w_c`` goes to
``+inf``, giving one threshold per candidate class.
"""

from __future__ import annotations

import numpy as np

from reliable_adc.uncertainty.conformal import Score, score_matrix


def class_prior(y: np.ndarray, n_classes: int, smoothing: float = 0.5) -> np.ndarray:
    """Class frequencies with additive smoothing, so no class gets zero prior."""
    counts = np.bincount(np.asarray(y), minlength=n_classes).astype(np.float64) + smoothing
    return counts / counts.sum()


def adjust_proba(proba: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """``p'(y | x) ∝ w_y p(y | x)``, renormalised per row."""
    p = np.asarray(proba, dtype=np.float64) * np.asarray(weights, dtype=np.float64)[None, :]
    return p / p.sum(axis=1, keepdims=True)


def em_prior(
    proba: np.ndarray, source_prior: np.ndarray, *, max_iter: int = 1000, tol: float = 1e-8
) -> np.ndarray:
    """Target class prior by EM on unlabelled posteriors (Saerens et al., 2002)."""
    source_prior = np.asarray(source_prior, dtype=np.float64)
    prior = source_prior.copy()
    for _ in range(max_iter):
        new = adjust_proba(proba, prior / source_prior).mean(axis=0)
        if np.abs(new - prior).max() < tol:
            return new
        prior = new
    return prior


def bbse_prior(
    proba_source: np.ndarray,
    y_source: np.ndarray,
    proba_target: np.ndarray,
    source_prior: np.ndarray,
) -> np.ndarray:
    """Target class prior by black-box shift estimation (Lipton et al., 2018).

    ``proba_source``/``y_source`` are held-out labelled data from the training
    distribution. Negative weights from the least-squares solve are clipped to 0.
    """
    k = proba_source.shape[1]
    pred_s = np.asarray(proba_source).argmax(1)
    joint = np.zeros((k, k))
    np.add.at(joint, (pred_s, np.asarray(y_source)), 1.0)
    joint /= len(y_source)  # joint[i, j] = P_source(pred = i, y = j)
    mu = np.bincount(np.asarray(proba_target).argmax(1), minlength=k) / len(proba_target)
    w, *_ = np.linalg.lstsq(joint, mu, rcond=None)
    prior = np.clip(w, 0.0, None) * np.asarray(source_prior, dtype=np.float64)
    if prior.sum() <= 0:
        return np.asarray(source_prior, dtype=np.float64).copy()
    return prior / prior.sum()


def weighted_threshold_per_class(
    proba_cal: np.ndarray,
    y_cal: np.ndarray,
    weights: np.ndarray,
    alpha: float,
    *,
    score: Score = "lac",
    u: np.ndarray | None = None,
) -> np.ndarray:
    """Label-shift conformal thresholds (Podkopaev and Ramdas, 2021).

    For candidate class ``c`` the threshold is the ``1 - alpha`` quantile of the
    calibration scores weighted by ``w_{y_i}``, plus a point mass ``w_c`` at
    ``+inf`` for the test point. Use the result with
    :func:`reliable_adc.uncertainty.conformal.predict_sets` and the same ``score``.
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    y_cal = np.asarray(y_cal)
    weights = np.asarray(weights, dtype=np.float64)
    s = score_matrix(proba_cal, score, u)[np.arange(len(y_cal)), y_cal]
    order = np.argsort(s, kind="stable")
    s_sorted = s[order]
    cum = np.cumsum(weights[y_cal][order])
    total = cum[-1] if len(cum) else 0.0
    out = np.empty(len(weights))
    for c, w_c in enumerate(weights):
        # smallest s with weighted CDF >= 1 - alpha once w_c sits at +inf
        level = (1.0 - alpha) * (total + w_c)
        idx = int(np.searchsorted(cum, level - 1e-12))
        out[c] = s_sorted[idx] if idx < len(s_sorted) else np.inf
    return out


def weighted_threshold_for_risk(
    conf: np.ndarray, correct: np.ndarray, sample_weights: np.ndarray, target_risk: float
) -> float:
    """Lowest confidence threshold whose importance-weighted selective risk meets the target.

    The plug-in rule of :func:`reliable_adc.uncertainty.selective.threshold_for_risk`
    with each calibration sample weighted by ``w_{y_i}``, so the risk estimate refers
    to the target class mix. Returns ``inf`` when no threshold qualifies.
    """
    conf = np.asarray(conf, dtype=np.float64)
    if len(conf) == 0:
        return float("inf")
    errors = 1.0 - np.asarray(correct, dtype=np.float64)
    sw = np.asarray(sample_weights, dtype=np.float64)
    order = np.argsort(-conf, kind="stable")
    c = conf[order]
    cum_w = np.cumsum(sw[order])
    cum_err = np.cumsum(sw[order] * errors[order])
    ends = np.flatnonzero(np.r_[c[1:] != c[:-1], True])
    with np.errstate(invalid="ignore", divide="ignore"):
        risk = np.where(cum_w[ends] > 0, cum_err[ends] / cum_w[ends], 1.0)
    ok = np.flatnonzero(risk <= target_risk + 1e-12)
    return float(c[ends[ok[-1]]]) if len(ok) else float("inf")
