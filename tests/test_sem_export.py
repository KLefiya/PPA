"""ONNX export of a trained SEM run (needs the ``deploy`` extra; runs in the CI cpp job)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from reliable_adc.config import load_config  # noqa: E402
from sem_fakes import write_fake_carinthia  # noqa: E402

pytestmark = pytest.mark.torch
ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_export_matches_pytorch_with_fitted_temperature(tmp_path):
    data = write_fake_carinthia(tmp_path / "raw")
    processed = tmp_path / "processed"
    _load("prep", "scripts/prepare_carinthia.py").main(
        ["--data", str(data), "--out", str(processed), "--size", "256", "--n-folds", "3"]
    )
    from reliable_adc.sem.train import train_sem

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
    onnx_path = tmp_path / "deploy" / "model.onnx"
    _load("exp", "scripts/export_sem_onnx.py").main([str(run), "--out", str(onnx_path)])
    meta = json.loads(onnx_path.with_suffix(".json").read_text())
    assert meta["temperature"] > 0 and meta["image_size"] == 64

    x = np.load(processed / "carinthia_256.npz")["x"][:5]
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    proba = sess.run(None, {"image": x})[0]
    assert proba.shape == (5, 4)
    np.testing.assert_allclose(proba.sum(1), 1.0, atol=1e-5)

    from reliable_adc.sem.data import CLASS_NAMES
    from reliable_adc.sem.export import DeployModel
    from reliable_adc.sem.models import build_sem_model

    net = build_sem_model({**cfg["model"], "pretrained": False}, len(CLASS_NAMES), 64)
    net.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    with torch.no_grad():
        ref = DeployModel(net, 64, meta["temperature"])(torch.from_numpy(x)).numpy()
    assert np.abs(proba - ref).max() < 1e-4
