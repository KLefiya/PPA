"""Novelty gate shared by Python and the C++ runtime."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from reliable_adc.sem.gate import AUTO, NOVEL, REVIEW, Gate, build_gate
from reliable_adc.sem.novelty import gated_routing
from reliable_adc.sem.reliability import knn_scores

ROOT = Path(__file__).resolve().parents[1]


def _closed_and_novel(rng: np.random.Generator, n: int, d: int = 8):
    centres = np.eye(d)[:4] * 4
    y = rng.integers(0, 4, n)
    f = centres[y] + rng.normal(size=(n, d))
    logits = 3 * f[:, :4] + rng.normal(size=(n, 4))
    p = np.exp(logits - logits.max(1, keepdims=True))
    return f, p / p.sum(1, keepdims=True), y


def test_gate_matches_gated_routing_and_round_trips(tmp_path):
    rng = np.random.default_rng(0)
    f_tr, _, _ = _closed_and_novel(rng, 400)
    f_val, p_val, y_val = _closed_and_novel(rng, 300)
    f_te, p_te, y_te = _closed_and_novel(rng, 300)
    f_nov = rng.normal(size=(40, 8)) + np.r_[np.zeros(4), 4 * np.ones(4)]
    p_nov = rng.dirichlet(np.ones(4) * 0.3, 40)

    gate = build_gate(f_tr, f_val, p_val, y_val, k=10, keep=0.95, target=0.05)
    ref = gated_routing(
        p_val, y_val, knn_scores(f_tr, f_val), p_te, y_te, knn_scores(f_tr, f_te),
        p_nov, knn_scores(f_tr, f_nov), target=0.05, keep=0.95,
    )  # fmt: skip
    r_te, r_nov = gate.route(p_te, f_te), gate.route(p_nov, f_nov)
    assert np.isclose((r_te == AUTO).mean(), ref["auto_share"])
    assert np.isclose((r_nov == AUTO).mean(), ref["novel_auto"])
    assert np.isclose((r_nov == NOVEL).mean(), ref["novel_flagged"])
    assert (r_nov == NOVEL).mean() > 0.9 and set(np.unique(r_te)) <= {AUTO, REVIEW, NOVEL}

    back = Gate.load(gate.save(tmp_path / "g.gate"))
    assert back.k == 10 and back.cutoff == gate.cutoff and back.threshold == gate.threshold
    np.testing.assert_array_equal(back.bank, gate.bank)
    np.testing.assert_array_equal(back.route(p_te, f_te), r_te)
    (tmp_path / "bad.gate").write_bytes(b"NOTAGATE" + bytes(40))
    with pytest.raises(ValueError, match="not a gate file"):
        Gate.load(tmp_path / "bad.gate")


@pytest.mark.torch
def test_build_gate_script_on_a_trained_run(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from reliable_adc.config import load_config
    from reliable_adc.sem.train import train_sem
    from sem_fakes import write_fake_carinthia

    def load(name: str, rel: str):
        spec = importlib.util.spec_from_file_location(name, ROOT / rel)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    data = write_fake_carinthia(tmp_path / "raw")
    processed = tmp_path / "processed"
    load("prep", "scripts/prepare_carinthia.py").main(
        ["--data", str(data), "--out", str(processed), "--size", "256", "--n-folds", "3"]
    )
    cfg = load_config(
        ROOT / "configs" / "sem" / "base.yaml",
        [
            f"data.path={processed / 'carinthia_256.npz'}",
            f"data.folds={processed / 'carinthia_folds.npz'}",
            f"output.root={tmp_path / 'runs'}",
            "model.arch=resnet18",
            "model.pretrained=false",
            "model.image_size=64",
            "train.epochs=1",
            "train.batch_size=16",
            "train.device=cpu",
        ],
    )
    run = train_sem(cfg)
    model = tmp_path / "deploy" / "r18.onnx"
    load("exp", "scripts/export_sem_onnx.py").main([str(run), "--out", str(model)])
    assert json.loads(model.with_suffix(".json").read_text())["outputs"] == ["proba", "features"]
    out = tmp_path / "deploy" / "r18.gate"
    load("gate", "scripts/build_sem_gate.py").main(
        [str(model), "--data", str(processed / "carinthia_256.npz"), "--out", str(out),
         "--target", "0.2", "--threads", "1"]
    )  # fmt: skip
    report = json.loads((tmp_path / "deploy" / "r18.gate.json").read_text())
    gate = Gate.load(out)
    assert gate.bank.shape == (report["n_bank"], report["dim"]) and report["dim"] == 512
    assert np.allclose(np.linalg.norm(gate.bank, axis=1), 1, atol=1e-5)
    assert report["test"]["gated"]["n"] > 0
    # the threshold is refitted on the images the gate passes, so the gated auto
    # share is not bounded by the confidence-only one
    for part in ("gated", "confidence_only"):
        assert 0 <= report["test"][part]["auto_share"] <= 1
