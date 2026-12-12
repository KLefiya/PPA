"""Novelty-gated routing and the leave-one-class-out driver, on synthetic embeddings."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from reliable_adc.sem.novelty import gate_cutoff, gated_routing, leave_one_class_out
from reliable_adc.sem.reliability import evaluate_run
from reliable_adc.sem.splits import (
    CLOSED_LABELS,
    NOVEL_LABELS,
    closed_index,
    fingerprint,
    make_folds,
)

ROOT = Path(__file__).resolve().parents[1]


def confident(y: np.ndarray, k: int = 3, p: float = 0.97) -> np.ndarray:
    out = np.full((len(y), k), (1 - p) / (k - 1))
    out[np.arange(len(y)), y] = p
    return out


def test_gate_cutoff_keeps_the_requested_share():
    s = np.arange(1000, dtype=float)
    assert (s <= gate_cutoff(s, 0.95)).mean() == pytest.approx(0.95, abs=0.002)
    with pytest.raises(ValueError):
        gate_cutoff(s, 0.0)


def test_gate_stops_confident_novel_images_that_the_threshold_lets_through():
    rng = np.random.default_rng(0)
    yv, yt = rng.integers(0, 3, 500), rng.integers(0, 3, 500)
    p_val, p_test = confident(yv), confident(yt)
    p_novel = confident(np.zeros(50, int))  # novel images look just as confident
    s_val, s_test = rng.random(500), rng.random(500)
    s_novel = rng.random(50) + 2.0  # but are far from the training embeddings
    base = gated_routing(p_val, yv, None, p_test, yt, None, p_novel, None)
    gated = gated_routing(p_val, yv, s_val, p_test, yt, s_test, p_novel, s_novel, keep=0.95)
    assert base["novel_auto"] == 1.0 and base["auto_share"] == 1.0
    assert gated["novel_auto"] == 0.0 and gated["novel_flagged"] == 1.0
    assert gated["auto_share"] == pytest.approx(0.95, abs=0.03)
    assert gated["risk"] == 0.0


def clustered_features(n_per: tuple[int, ...] = (60, 400, 120, 100), d: int = 16, seed: int = 0):
    """Four closed classes as separate clusters, plus a few rare-class images."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 1, (len(n_per), d)) * 4
    feats, labels = [], []
    for c, n in enumerate(n_per):
        feats.append(centres[c] + rng.normal(0, 0.6, (n, d)))
        labels += [CLOSED_LABELS[c]] * n
    feats.append(rng.normal(0, 0.6, (12, d)))
    labels += [NOVEL_LABELS[0]] * 12
    return np.vstack(feats).astype(np.float32), np.array(labels)


def test_leave_one_class_out_detects_the_held_out_cluster():
    feats, labels = clustered_features()
    groups = np.arange(len(labels))
    fold = make_folds(labels, groups, n_folds=3)[0]
    y = closed_index(labels)
    res = leave_one_class_out(feats, y, fold.train, fold.val, fold.test, held_out=2)
    assert res["n_novel"] == 120 and res["test_accuracy"] > 0.95
    assert res["auroc_knn"] > 0.95 and res["auroc_mahalanobis"] > 0.95
    assert res["knn0.95_novel_auto"] <= res["conf_novel_auto"]
    assert res["knn0.95_novel_auto"] < 0.1


def test_evaluate_run_reports_gated_routing_with_validation_features():
    rng = np.random.default_rng(1)
    k = 4

    def closed(n: int):
        y = rng.integers(0, k, n)
        lg = rng.normal(0, 1, (n, k))
        lg[np.arange(n), y] += 6
        return y, lg, np.eye(k)[y] * 4 + rng.normal(0, 0.5, (n, k))

    vy, vl, vf = closed(400)
    ty, tl, tf = closed(600)
    try_, _, trf = closed(600)
    novel_l = np.zeros((20, k))
    novel_l[:, 0] = 8.0  # confidently class 0
    novel_f = rng.normal(0, 0.5, (20, k)) + 2.0
    logits = {
        "val_logits": vl,
        "val_y": vy,
        "test_logits": tl,
        "test_y": ty,
        "novel_logits": novel_l,
    }
    feats = {
        "train_features": trf, "train_y": try_, "val_features": vf,
        "test_features": tf, "novel_features": novel_f,
    }  # fmt: skip
    res = evaluate_run(logits, feats)
    assert res["gate_conf_novel_auto"] > 0.9
    assert res["gate_knn0.95_novel_auto"] < 0.2
    assert res["gate_knn0.95_auto_share"] < res["gate_conf_auto_share"]
    # without validation features the gate is skipped, the AUROCs are not
    del feats["val_features"]
    res = evaluate_run(logits, feats)
    assert "gate_conf_auto_share" not in res and "auroc_knn" in res


def test_loco_script_writes_a_row_per_class(tmp_path):
    feats, labels = clustered_features()
    names = np.array([f"img{i:04d}.jpg" for i in range(len(labels))])
    groups = np.arange(len(labels))
    data = tmp_path / "carinthia_256.npz"
    np.savez(
        data, x=np.zeros((len(labels), 4, 4), np.uint8), label=labels, name=names, group=groups
    )
    fold_arrays = {"fingerprint": np.array(fingerprint([str(n) for n in names]))}
    for f in make_folds(labels, groups, n_folds=2):
        for part in ("train", "val", "test", "novel"):
            fold_arrays[f"f{f.fold}_{part}"] = getattr(f, part)
    folds = tmp_path / "folds.npz"
    np.savez(folds, **fold_arrays)
    fpath = tmp_path / "toy.npz"
    np.savez(fpath, features=feats, name=names)
    spec = importlib.util.spec_from_file_location("loco", ROOT / "scripts/run_sem_loco.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "out"
    mod.main(
        ["--data", str(data), "--folds", str(folds), "--features", str(fpath), "--out", str(out)]
    )
    res = json.loads((out / "results.json").read_text())
    assert len(res["runs"]) == 2 * 4
    assert set(res["summary"]["toy"]) == {"class1", "class3", "class4", "class6"}
    assert (out / "summary.md").read_text().count("| toy |") == 4
