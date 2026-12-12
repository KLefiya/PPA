"""Novelty-gated routing, and a leave-one-class-out test of it.

The A+ reliability run showed that a confidence threshold does not stop unseen
defect types: at a 1% risk target, 73-100% of the 12 rare-class images were
auto-classified. This module adds a gate in front of the confidence threshold:

1. **Novelty gate.** A feature-space score (kNN or Mahalanobis distance to the
   training embeddings) is compared with a cut-off set on closed-set validation
   images so that a chosen share of them (``keep``, e.g. 95%) pass. Images above
   the cut-off go to review whatever their confidence.
2. **Confidence threshold.** On the validation images that pass the gate, the
   lowest confidence threshold that keeps selective risk within the target.

An image is auto-classified only when it passes both. Reported per policy:
closed-set auto share and realised risk, and the share of novel images that leak
into the auto route (each one is an error).

Twelve rare images give wide error bars, so :func:`leave_one_class_out` repeats
the test with each closed class held out in turn: the probe is trained on the
other classes, and every image of the held-out class is a novel query. This runs on
frozen embeddings (CPU); the held-out class is never seen in training.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression

from reliable_adc.sem.reliability import auroc, knn_scores, mahalanobis_scores, split_validation
from reliable_adc.uncertainty.calibration import fit_temperature, softmax
from reliable_adc.uncertainty.selective import threshold_for_risk

KEEPS = (0.95, 0.99)
GATES = ("knn", "mahalanobis")


def gate_cutoff(val_scores: np.ndarray, keep: float) -> float:
    """Score below which ``keep`` of closed-set validation images fall."""
    if not 0 < keep <= 1:
        raise ValueError(f"keep must be in (0, 1], got {keep}")
    return float(np.quantile(np.asarray(val_scores, dtype=np.float64), keep))


def gated_routing(
    p_val: np.ndarray,
    y_val: np.ndarray,
    s_val: np.ndarray | None,
    p_test: np.ndarray,
    y_test: np.ndarray,
    s_test: np.ndarray | None,
    p_novel: np.ndarray,
    s_novel: np.ndarray | None,
    target: float = 0.01,
    keep: float = 0.95,
) -> dict[str, float]:
    """Auto share, realised risk and novel leak for one gate-then-threshold policy.

    ``s_*`` are novelty scores (higher = more novel); ``None`` means no gate,
    i.e. the confidence threshold alone.
    """
    cut = float("inf") if s_val is None else gate_cutoff(s_val, keep)
    pass_v = np.ones(len(p_val), bool) if s_val is None else s_val <= cut
    correct_v = p_val.argmax(1) == y_val
    thr = threshold_for_risk(p_val.max(1)[pass_v], correct_v[pass_v], target)

    def auto(p: np.ndarray, s: np.ndarray | None) -> np.ndarray:
        a = p.max(1) >= thr
        return a if s is None else a & (s <= cut)

    auto_t = auto(p_test, s_test)
    auto_n = auto(p_novel, s_novel)
    correct_t = p_test.argmax(1) == y_test
    return {
        "auto_share": float(auto_t.mean()) if len(auto_t) else float("nan"),
        "risk": float(1 - correct_t[auto_t].mean()) if auto_t.any() else float("nan"),
        "novel_auto": float(auto_n.mean()) if len(auto_n) else float("nan"),
        "closed_flagged": float((s_test > cut).mean()) if s_test is not None else 0.0,
        "novel_flagged": float((s_novel > cut).mean())
        if s_novel is not None and len(s_novel)
        else 0.0,
    }


def routing_table(
    p_val: np.ndarray,
    y_val: np.ndarray,
    p_test: np.ndarray,
    y_test: np.ndarray,
    p_novel: np.ndarray,
    scores: dict[str, dict[str, np.ndarray]],
    target: float = 0.01,
    keeps: Sequence[float] = KEEPS,
) -> dict[str, float]:
    """Flat ``{policy_metric: value}`` for confidence-only and each gate and keep.

    ``scores[gate]`` holds ``val``, ``test`` and ``novel`` arrays.
    """
    out: dict[str, float] = {}
    base = gated_routing(p_val, y_val, None, p_test, y_test, None, p_novel, None, target)
    out.update({f"conf_{k}": v for k, v in base.items()})
    for gate, s in scores.items():
        for keep in keeps:
            res = gated_routing(
                p_val, y_val, s["val"], p_test, y_test, s["test"], p_novel, s["novel"], target, keep
            )
            out.update({f"{gate}{keep}_{k}": v for k, v in res.items()})
    return out


def _l2(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def leave_one_class_out(
    features: np.ndarray,
    y: np.ndarray,
    train: np.ndarray,
    val: np.ndarray,
    test: np.ndarray,
    held_out: int,
    target: float = 0.01,
    seed: int = 0,
) -> dict[str, Any]:
    """Hold out closed class ``held_out``; probe the rest; score every held-out image.

    ``train``, ``val`` and ``test`` are one fold's closed-set indices. Images of the
    held-out class are dropped from all three, and every image of that class in the
    dataset becomes a novel query (none is seen in training, so all are fair).
    """
    x = _l2(features)
    keep_cls = np.setdiff1d(np.unique(y[y >= 0]), [held_out])
    remap = {c: i for i, c in enumerate(keep_cls)}

    def part(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        idx = idx[np.isin(y[idx], keep_cls)]
        return idx, np.array([remap[c] for c in y[idx]], dtype=np.int64)

    tr, ytr = part(train)
    va, yva = part(val)
    te, yte = part(test)
    nov = np.flatnonzero(y == held_out)

    clf = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed)
    clf.fit(x[tr], ytr)

    half_t, half_r = split_validation(yva, seed)
    logit = {n: clf.decision_function(x[i]) for n, i in (("val", va), ("test", te), ("novel", nov))}
    temp = fit_temperature(logit["val"][half_t], yva[half_t])
    p = {n: softmax(v, temp) for n, v in logit.items()}
    p_val_r, y_val_r = p["val"][half_r], yva[half_r]

    feats = {"val": x[va][half_r], "test": x[te], "novel": x[nov]}
    scores = {
        "knn": {n: knn_scores(x[tr], f) for n, f in feats.items()},
        "mahalanobis": {n: mahalanobis_scores(x[tr], ytr, f) for n, f in feats.items()},
    }
    out: dict[str, Any] = {
        "held_out": int(held_out),
        "n_train": len(tr),
        "n_test": len(te),
        "n_novel": len(nov),
        "test_accuracy": float((p["test"].argmax(1) == yte).mean()),
        "auroc_msp": auroc(1 - p["test"].max(1), 1 - p["novel"].max(1)),
        "auroc_energy": auroc(
            -temp * logsumexp(logit["test"] / temp, axis=1),
            -temp * logsumexp(logit["novel"] / temp, axis=1),
        ),
    }
    for gate, s in scores.items():
        out[f"auroc_{gate}"] = auroc(s["test"], s["novel"])
    # validation scores for the gate come from the threshold half only
    out.update(routing_table(p_val_r, y_val_r, p["test"], yte, p["novel"], scores, target))
    return out
