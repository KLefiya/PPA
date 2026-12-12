"""Reliability layer for SEM classifiers: the M2 methods plus novel-defect routing.

Everything works on saved outputs (``logits.npz``, optional ``features.npz`` and
``shift_logits.npz``), on the CPU:

1. The validation slice is split in two stratified halves: one fits a temperature,
   the other sets selective thresholds and conformal quantiles with the temperature
   fixed (the same protocol as M2).
2. On the closed-set test images: calibration, risk and coverage at target error
   rates, conformal coverage and set sizes, three-way routing.
3. On the rare classes held out as novel defects: how many would be auto-classified
   (each one is an error by definition) and how well novelty scores separate them
   from closed-set test images (AUROC).
4. On the imaging-shifted test images: whether the thresholds chosen on clean
   validation data still deliver their target, whether BBSD flags the shift from
   outputs alone, and what a few reviewed shifted images recover
   (``sem/shift_response.py``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score

from reliable_adc.metrics import ece, macro_f1
from reliable_adc.uncertainty.calibration import fit_temperature, softmax
from reliable_adc.uncertainty.conformal import calibrate, predict_sets, set_metrics
from reliable_adc.uncertainty.routing import AUTO, route, routing_metrics
from reliable_adc.uncertainty.selective import evaluate_threshold, threshold_for_risk

TARGETS = (0.01, 0.02, 0.05)
ALPHAS = (0.05, 0.1)


def split_validation(y: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Stratified halves of the validation indices: (temperature, thresholds)."""
    rng = np.random.default_rng(seed)
    a, b = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        a.append(idx[: len(idx) // 2])
        b.append(idx[len(idx) // 2 :])
    return np.sort(np.concatenate(a)), np.sort(np.concatenate(b))


def mahalanobis_scores(
    train_f: np.ndarray, train_y: np.ndarray, query: np.ndarray, shrinkage: float = 1e-3
) -> np.ndarray:
    """Minimum class-conditional Mahalanobis distance with a shared (tied) covariance."""
    train_f = train_f.astype(np.float64)
    classes = np.unique(train_y)
    means = np.stack([train_f[train_y == c].mean(0) for c in classes])
    centred = train_f - means[np.searchsorted(classes, train_y)]
    cov = centred.T @ centred / len(train_f)
    cov += shrinkage * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
    prec = np.linalg.inv(cov)
    q = query.astype(np.float64)
    d = [np.einsum("ij,jk,ik->i", q - m, prec, q - m) for m in means]
    return np.min(np.stack(d, 1), axis=1)


def knn_scores(train_f: np.ndarray, query: np.ndarray, k: int = 10) -> np.ndarray:
    """Cosine distance to the k-th nearest training embedding (Sun et al., 2022)."""

    def norm(x: np.ndarray) -> np.ndarray:
        x = x.astype(np.float64)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    sims = norm(query) @ norm(train_f).T
    k = min(k, sims.shape[1])
    return 1 - np.sort(sims, axis=1)[:, -k]


def auroc(closed_scores: np.ndarray, novel_scores: np.ndarray) -> float:
    if len(novel_scores) == 0 or len(closed_scores) == 0:
        return float("nan")
    y = np.r_[np.zeros(len(closed_scores)), np.ones(len(novel_scores))]
    return float(roc_auc_score(y, np.r_[closed_scores, novel_scores]))


def is_normalised(logits: np.ndarray, atol: float = 1e-4) -> bool:
    """True if rows are already log-probabilities (classical runs, ensembles).

    Normalisation removes the per-sample offset of the logits, which is exactly what
    the energy score reads, so energy is only reported for raw network logits.
    """
    return bool(np.allclose(logsumexp(logits, axis=1), 0.0, atol=atol))


def feature_scores(
    members: Sequence[dict[str, np.ndarray]], val_index: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """Mahalanobis and kNN novelty scores on test and novel images, averaged over members.

    For a single run this is that run's scores; for a seed ensemble each member is
    scored in its own embedding space and the scores are averaged, so the ensemble
    row reflects every member rather than the first.

    With ``val_index`` and saved ``val_features``, the selected validation rows are
    scored too (``*_val``), for setting a novelty-gate cut-off.
    """
    parts = ["test", "novel"]
    if val_index is not None and all("val_features" in f for f in members):
        parts.append("val")
    out: dict[str, list[np.ndarray]] = {f"{s}_{p}": [] for s in ("maha", "knn") for p in parts}
    for f in members:
        tf, ty = f["train_features"], f["train_y"]
        for p in parts:
            q = f[f"{p}_features"]
            if p == "val":
                q = q[val_index]
            out[f"maha_{p}"].append(mahalanobis_scores(tf, ty, q))
            out[f"knn_{p}"].append(knn_scores(tf, q))
    return {k: np.mean(np.stack(v), axis=0) for k, v in out.items()}


def evaluate_run(
    logits: dict[str, np.ndarray],
    features: dict[str, np.ndarray] | Sequence[dict[str, np.ndarray]] | None = None,
    shift: dict[str, np.ndarray] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """All reliability metrics for one run, or one ensemble given averaged logits.

    ``features`` is one run's ``features.npz`` contents, or a list of them (one per
    ensemble member).
    """
    vy, ty = logits["val_y"], logits["test_y"]
    k = logits["val_logits"].shape[1]
    half_t, half_r = split_validation(vy, seed)
    temp = fit_temperature(logits["val_logits"][half_t], vy[half_t])
    p_val = softmax(logits["val_logits"][half_r], temp)
    p_test = softmax(logits["test_logits"], temp)
    p_raw = softmax(logits["test_logits"])
    novel = logits.get("novel_logits")
    p_novel = softmax(novel, temp) if novel is not None and len(novel) else np.zeros((0, k))
    y_r = vy[half_r]
    correct_r = p_val.argmax(1) == y_r
    out: dict[str, Any] = {
        "temperature": float(temp),
        "accuracy": float((p_test.argmax(1) == ty).mean()),
        "macro_f1": macro_f1(ty, p_test.argmax(1), k),
        "ece_raw": ece(ty, p_raw),
        "ece_ts": ece(ty, p_test),
        "n_test": len(ty),
        "n_novel": len(p_novel),
    }

    thresholds = {t: threshold_for_risk(p_val.max(1), correct_r, t) for t in TARGETS}
    for t, thr in thresholds.items():
        res = evaluate_threshold(p_test.max(1), p_test.argmax(1) == ty, thr)
        out[f"sel{t}_coverage"] = res["coverage"]
        out[f"sel{t}_risk"] = res["risk"]
        out[f"sel{t}_novel_auto"] = (
            float((p_novel.max(1) >= thr).mean()) if len(p_novel) else float("nan")
        )

    for a in ALPHAS:
        q = calibrate(p_val, y_r, a, score="lac")
        sets = predict_sets(p_test, q, score="lac")
        sm = set_metrics(sets, ty)
        rm = routing_metrics(sets, ty, route(sets))
        out[f"lac{a}_coverage"] = sm["coverage"]
        out[f"lac{a}_size"] = sm["mean_size"]
        out[f"lac{a}_auto_share"] = rm["auto_share"]
        out[f"lac{a}_auto_purity"] = rm["auto_purity"]
        if len(p_novel):
            out[f"lac{a}_novel_auto"] = float(
                (route(predict_sets(p_novel, q, score="lac")) == AUTO).mean()
            )

    if len(p_novel):
        out["auroc_msp"] = auroc(1 - p_test.max(1), 1 - p_novel.max(1))
        if not is_normalised(logits["test_logits"]):
            energy = {
                n: -temp * logsumexp(logits[n] / temp, axis=1)
                for n in ("test_logits", "novel_logits")
            }
            out["auroc_energy"] = auroc(energy["test_logits"], energy["novel_logits"])
        if features is not None:
            members = [features] if isinstance(features, dict) else list(features)
            fs = feature_scores(members, half_r)
            out["auroc_mahalanobis"] = auroc(fs["maha_test"], fs["maha_novel"])
            out["auroc_knn"] = auroc(fs["knn_test"], fs["knn_novel"])
            if "knn_val" in fs:
                from reliable_adc.sem.novelty import routing_table

                gates = {
                    g: {p: fs[f"{key}_{p}"] for p in ("val", "test", "novel")}
                    for g, key in (("knn", "knn"), ("mahalanobis", "maha"))
                }
                routed = routing_table(p_val, y_r, p_test, ty, p_novel, gates)
                out.update({f"gate_{k}": v for k, v in routed.items()})

    if shift:
        from reliable_adc.sem.shift_response import shift_response

        shifted = {n: lg for n, lg in shift.items() if n != "test_y"}
        out.update(shift_response(p_val, p_test, shifted, ty, temp, seed=seed))
        q = calibrate(p_val, y_r, 0.1, score="lac")
        for name, lg in shift.items():
            if name == "test_y":
                continue
            p = softmax(lg, temp)
            res = evaluate_threshold(p.max(1), p.argmax(1) == ty, thresholds[0.01])
            out[f"shift_{name}_macro_f1"] = macro_f1(ty, p.argmax(1), k)
            out[f"shift_{name}_ece"] = ece(ty, p)
            out[f"shift_{name}_sel0.01_risk"] = res["risk"]
            out[f"shift_{name}_sel0.01_coverage"] = res["coverage"]
            out[f"shift_{name}_lac0.1_coverage"] = set_metrics(predict_sets(p, q, score="lac"), ty)[
                "coverage"
            ]
    return out
