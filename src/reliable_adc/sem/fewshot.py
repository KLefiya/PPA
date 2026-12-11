"""Few-shot probes on frozen embeddings: how many labelled images does a class need?

For each number of shots per class, training images are sampled from a fold's
training part (repeatedly, with different seeds), and two probes are fitted on
L2-normalised embeddings:

* ``knn``: cosine nearest neighbours (k = min(5, shots));
* ``linear``: multinomial logistic regression with balanced class weights.

Test images are the fold's full closed-set test part.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from reliable_adc.metrics import macro_f1

PROBES = ("knn", "linear")


def l2_normalise(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def sample_shots(
    index: np.ndarray, y: np.ndarray, shots: int | None, rng: np.random.Generator
) -> np.ndarray:
    """``shots`` images per class from ``index`` (all of a class if it has fewer); None = all."""
    if shots is None:
        return index
    chosen = []
    for c in np.unique(y[index]):
        pool = index[y[index] == c]
        chosen.append(rng.choice(pool, min(shots, len(pool)), replace=False))
    return np.concatenate(chosen)


def fit_probe(name: str, x: np.ndarray, y: np.ndarray, shots: int | None, seed: int):
    if name == "knn":
        k = min(5, shots) if shots else 5
        return KNeighborsClassifier(n_neighbors=k, metric="cosine", weights="distance").fit(x, y)
    if name == "linear":
        clf = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed)
        return clf.fit(x, y)
    raise ValueError(f"unknown probe {name!r}; choose from {PROBES}")


def fewshot_curve(
    features: np.ndarray,
    y: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    shots_list: Sequence[int | None],
    repeats: int,
    n_classes: int,
    seed: int = 0,
) -> dict[str, dict[str, dict[str, float]]]:
    """``{probe: {shots: {"mean", "std", "n"}}}`` of test macro-F1 over repeats."""
    x = l2_normalise(features)
    out: dict[str, dict[str, dict[str, float]]] = {p: {} for p in PROBES}
    for shots in shots_list:
        n_rep = 1 if shots is None else repeats
        scores: dict[str, list[float]] = {p: [] for p in PROBES}
        for r in range(n_rep):
            rng = np.random.default_rng([seed, r, 0 if shots is None else shots])
            idx = sample_shots(train, y, shots, rng)
            for p in PROBES:
                pred = fit_probe(p, x[idx], y[idx], shots, seed).predict(x[test])
                scores[p].append(macro_f1(y[test], pred, n_classes))
        key = "all" if shots is None else str(shots)
        for p in PROBES:
            v = np.asarray(scores[p])
            out[p][key] = {"mean": float(v.mean()), "std": float(v.std()), "n": len(v)}
    return out
