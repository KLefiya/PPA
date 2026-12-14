"""INT8 quantization of an exported SEM run (needs the ``deploy`` extra)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from reliable_adc.sem.quantize import compare, selective

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _proba(y: np.ndarray, conf: float, rng: np.random.Generator) -> np.ndarray:
    p = rng.dirichlet(np.ones(4), len(y)) * (1 - conf)
    p[np.arange(len(y)), y] += conf
    return p


def test_compare_reports_agreement_and_both_thresholds():
    rng = np.random.default_rng(0)
    y_val, y_test = rng.integers(0, 4, 200), rng.integers(0, 4, 300)
    ref = (_proba(y_val, 0.8, rng), _proba(y_test, 0.8, rng))
    # a "quantized" copy: same predictions, confidences shrunk towards uniform
    shrunk = tuple(0.7 * p + 0.3 / 4 for p in ref)
    out = compare({"fp32": ref, "int8": shrunk}, y_val, y_test, np.arange(0, 200, 2))
    assert out["fp32"]["argmax_agreement"] == out["int8"]["argmax_agreement"] == 1.0
    assert out["fp32"]["max_abs_diff"] == 0.0 and out["int8"]["max_abs_diff"] > 0
    # the FP32 threshold sits above every shrunk confidence, so it accepts less
    reused, own = out["int8"]["selective_fp32_threshold"], out["int8"]["selective_own_threshold"]
    assert reused["coverage"] <= own["coverage"]
    assert selective(ref[1], y_test, np.inf) == {"threshold": np.inf, "coverage": 0.0, "risk": 0.0}


@pytest.mark.torch
def test_quantize_script_on_a_trained_run(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from reliable_adc.config import load_config
    from reliable_adc.sem.train import train_sem
    from sem_fakes import write_fake_carinthia

    data = write_fake_carinthia(tmp_path / "raw")
    processed = tmp_path / "processed"
    _load("prep", "scripts/prepare_carinthia.py").main(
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
    onnx_path = tmp_path / "deploy" / "r18.onnx"
    _load("exp", "scripts/export_sem_onnx.py").main([str(run), "--out", str(onnx_path)])
    out = tmp_path / "quant"
    _load("quant", "scripts/quantize_sem_onnx.py").main(
        [
            f"r18={onnx_path}",
            "--data",
            str(processed / "carinthia_256.npz"),
            "--out",
            str(out),
            "--n-calib",
            "16",
            "--batches",
            "1",
            "4",
        ]
    )
    res = json.loads((out / "quant.json").read_text())["r18"]["variants"]
    assert set(res) == {"fp32", "int8_dynamic", "int8_static", "int8_static_safe"}
    assert res["fp32"]["argmax_agreement"] == 1.0
    for v in ("int8_dynamic", "int8_static", "int8_static_safe"):
        assert (tmp_path / "deploy" / f"r18.{v}.onnx").exists()
        assert json.loads((tmp_path / "deploy" / f"r18.{v}.json").read_text())["run"] == str(run)
        assert 0.0 <= res[v]["argmax_agreement"] <= 1.0
        assert res[v]["latency_1thread"]["4"]["images_per_s"] > 0
    # static quantizes the convolutions; dynamic only the linear head of a CNN
    assert res["int8_static"]["size_mb"] < 0.5 * res["fp32"]["size_mb"]
    assert res["int8_dynamic"]["size_mb"] > 0.9 * res["fp32"]["size_mb"]
    assert "int8_static_safe" in (out / "quant.md").read_text()
    _assert_boundaries_float(onnx_path, tmp_path / "deploy" / "r18.int8_static_safe.onnx")


def _assert_boundaries_float(fp32: Path, safe: Path) -> None:
    """The stem conv and the logit layer of the safe model read float weights."""
    import onnx

    from reliable_adc.sem.quantize import boundary_nodes

    names = boundary_nodes(fp32)
    assert len(names) == 2
    graph = onnx.load(str(safe)).graph
    dequantized = {n.output[0] for n in graph.node if n.op_type == "DequantizeLinear"}
    by_name = {n.name: n for n in graph.node}
    for name in names:
        assert not set(by_name[name].input) & dequantized, name
    quantized = [n for n in graph.node if n.op_type == "Conv" and set(n.input) & dequantized]
    assert quantized, "the convolutions between stem and head are still int8"
