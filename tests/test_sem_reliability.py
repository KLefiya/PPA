"""SEM reliability layer on synthetic logits with a known structure."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from reliable_adc.sem.reliability import (
    auroc,
    evaluate_run,
    feature_scores,
    is_normalised,
    knn_scores,
    mahalanobis_scores,
    split_validation,
)

ROOT = Path(__file__).resolve().parents[1]
K = 4


def fake_outputs(seed: int = 0, n_val: int = 400, n_test: int = 800, n_novel: int = 12):
    """Confident-when-right logits for closed classes; diffuse logits and odd features for novel."""
    rng = np.random.default_rng(seed)

    def closed(n: int):
        y = rng.integers(0, K, n)
        logits = rng.normal(0, 1, (n, K))
        right = rng.random(n) < 0.9
        logits[np.arange(n), np.where(right, y, (y + 1) % K)] += 5
        feats = np.eye(K)[y] * 4 + rng.normal(0, 0.5, (n, K))
        return y, logits, feats

    vy, vl, _ = closed(n_val)
    ty, tl, tf = closed(n_test)
    try_, _, trf = closed(600)
    novel_l = rng.normal(0, 1, (n_novel, K)) + 1.0
    novel_f = rng.normal(0, 0.5, (n_novel, K)) + 2.0  # between the class means, far from each
    logits = {
        "val_logits": vl, "val_y": vy, "test_logits": tl, "test_y": ty,
        "test_index": np.arange(n_test), "novel_logits": novel_l,
    }  # fmt: skip
    features = {
        "train_features": trf,
        "train_y": try_,
        "test_features": tf,
        "novel_features": novel_f,
    }
    shift = {"test_y": ty, "noise_s3": tl * 0.3 + rng.normal(0, 1.5, tl.shape)}
    return logits, features, shift


def test_split_validation_is_stratified_and_disjoint():
    y = np.repeat([0, 1, 2], [10, 20, 31])
    a, b = split_validation(y)
    assert np.intersect1d(a, b).size == 0 and len(a) + len(b) == len(y)
    for c in range(3):
        assert abs((y[a] == c).sum() - (y[b] == c).sum()) <= 1


def test_distance_scores_flag_points_away_from_the_classes():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 200)
    train = np.eye(2)[y] * 5 + rng.normal(0, 0.3, (400, 2))
    near = np.array([[5.0, 0.0], [0.0, 5.0]])
    far = np.array([[-5.0, -5.0]])
    m = mahalanobis_scores(train, y, np.vstack([near, far]))
    k = knn_scores(train, np.vstack([near, far]))
    assert m[2] > m[:2].max() and k[2] > k[:2].max()
    assert auroc(np.array([0.1, 0.2]), np.array([0.9])) == 1.0
    assert np.isnan(auroc(np.array([0.1]), np.array([])))


def test_evaluate_run_reports_every_block():
    logits, features, shift = fake_outputs()
    res = evaluate_run(logits, features, shift)
    assert res["n_test"] == 800 and res["n_novel"] == 12
    assert res["ece_ts"] <= res["ece_raw"] + 0.02
    assert res["lac0.1_coverage"] == pytest.approx(0.9, abs=0.04)
    assert res["auroc_mahalanobis"] > 0.9 and res["auroc_knn"] > 0.9
    assert res["sel0.05_risk"] <= 0.08
    assert res["shift_noise_s3_macro_f1"] < res["macro_f1"]
    assert 0 <= res["sel0.01_novel_auto"] <= 1


def test_evaluate_run_without_novel_or_features():
    logits, _, _ = fake_outputs()
    del logits["novel_logits"]
    res = evaluate_run(logits)
    assert res["n_novel"] == 0 and "auroc_msp" not in res


def _write_run(path: Path, seed: int) -> None:
    logits, features, shift = fake_outputs(seed)
    path.mkdir(parents=True)
    np.savez(path / "logits.npz", **logits)
    np.savez(path / "features.npz", **features)
    np.savez(path / "shift_logits.npz", **shift)


def test_script_groups_models_folds_and_ensembles(tmp_path):
    root = tmp_path / "sem"
    for fold in (0, 1):
        for seed in (0, 1, 2):
            _write_run(root / f"dinov2_vits14_f{fold}_weighted_ce_s{seed}", seed=10 * fold + seed)
        _write_run(root / "classical" / f"fold{fold}", seed=100 + fold)
    (root / "unrelated").mkdir()
    np.savez((root / "unrelated" / "logits.npz"), x=np.zeros(1))
    spec = importlib.util.spec_from_file_location(
        "rel", ROOT / "scripts/evaluate_sem_reliability.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "out"
    mod.main([str(root), "--out", str(out)])
    res = json.loads((out / "results.json").read_text())
    assert set(res["models"]) == {
        "dinov2_vits14_weighted_ce",
        "dinov2_vits14_weighted_ce_ens3",
        "classical",
    }
    assert res["models"]["dinov2_vits14_weighted_ce"]["macro_f1"]["n"] == 2  # seed 0 only, 2 folds
    assert res["models"]["dinov2_vits14_weighted_ce_ens3"]["macro_f1"]["n"] == 2
    text = (out / "summary.md").read_text()
    assert "Novel defects" in text and "Imaging shift" in text
    assert "noise_s3 F1" in text  # corruption and severity kept together
    shift_section = text.split("### Imaging shift")[1]
    shift_row = next(ln for ln in shift_section.splitlines() if ln.startswith("| classical |"))
    assert "–" not in shift_row


def test_energy_is_skipped_for_normalised_log_probabilities():
    logits, features, _ = fake_outputs()
    assert "auroc_energy" in evaluate_run(logits, features)
    from scipy.special import log_softmax

    normalised = {
        k: (log_softmax(v, axis=1) if k.endswith("_logits") else v) for k, v in logits.items()
    }
    assert is_normalised(normalised["test_logits"]) and not is_normalised(logits["test_logits"])
    res = evaluate_run(normalised, features)
    assert "auroc_energy" not in res and "auroc_msp" in res


def test_ensemble_feature_scores_average_all_members():
    _, f1, _ = fake_outputs(seed=1)
    _, f2, _ = fake_outputs(seed=2)
    single1, single2 = feature_scores([f1]), feature_scores([f2])
    both = feature_scores([f1, f2])
    np.testing.assert_allclose(both["knn_test"], (single1["knn_test"] + single2["knn_test"]) / 2)
    assert not np.allclose(both["maha_novel"], single1["maha_novel"])
