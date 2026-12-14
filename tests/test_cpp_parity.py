"""C++ runtime vs Python on the same images. Needs a built ``sem_infer``.

Runs only when ``SEM_INFER_BIN`` points at the binary (the CI ``cpp`` job builds it);
skipped otherwise, so the Python-only jobs stay fast.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from reliable_adc.sem.export import DeployModel, export_onnx  # noqa: E402
from reliable_adc.sem.models import build_sem_model  # noqa: E402
from sem_fakes import fake_sem  # noqa: E402

BINARY = os.environ.get("SEM_INFER_BIN")
pytestmark = [
    pytest.mark.torch,
    pytest.mark.skipif(not BINARY, reason="set SEM_INFER_BIN to a built cpp/ sem_infer"),
]
ROOT = Path(__file__).resolve().parents[1]


def test_cpp_matches_python(tmp_path):
    rng = np.random.default_rng(0)
    paths = []
    for i, label in enumerate([1, 3, 4, 6, 3, 1]):
        image, _ = fake_sem(label, rng, size=480)
        p = tmp_path / f'img,"{i}".jpg'  # a comma and quotes must survive the CSV
        cv2.imwrite(str(p), image)
        paths.append(str(p))
    images = tmp_path / "list.txt"
    images.write_text("\n".join(paths) + "\n")

    torch.manual_seed(0)
    deploy = DeployModel(build_sem_model({"arch": "resnet18", "pretrained": False}, 4, 64), 64, 1.7)
    model = export_onnx(deploy, tmp_path / "model.onnx")

    spec = importlib.util.spec_from_file_location("parity", ROOT / "scripts/check_cpp_parity.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    res = mod.compare(Path(BINARY), images, model, None, repeat=1)  # type: ignore[arg-type]

    assert res["max_abs_diff_cpp_vs_python_ort"] < 1e-4
    assert res["argmax_agreement_cpp_vs_python_ort"] == 1.0
    # OpenCV may differ in version between the pip wheel and the system library the
    # binary links, so masks are compared by overlap; in practice they are identical.
    assert res["mask_iou_mean"] > 0.99

    prepared = np.stack([mod.python_prepare(p) for p in paths])
    with torch.no_grad():
        ref = deploy(torch.from_numpy(prepared)).numpy()
    import onnxruntime as ort

    sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    assert np.abs(sess.run(None, {"image": prepared})[0] - ref).max() < 1e-4


def _images(tmp_path: Path, n: int = 6) -> Path:
    rng = np.random.default_rng(1)
    paths = []
    for i in range(n):
        image, _ = fake_sem([1, 3, 4, 6][i % 4], rng, size=480)
        cv2.imwrite(str(tmp_path / f"{i}.jpg"), image)
        paths.append(str(tmp_path / f"{i}.jpg"))
    (tmp_path / "list.txt").write_text("\n".join(paths) + "\n")
    return tmp_path / "list.txt"


@pytest.mark.parametrize("preset", ["nlm_s11", "nlm_t3s7", "bilateral", "median"])
def test_cpp_presets_match_python(tmp_path, preset):
    spec = importlib.util.spec_from_file_location("parity2", ROOT / "scripts/check_cpp_parity.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    res = mod.compare(Path(BINARY), _images(tmp_path), None, None, repeat=1, preset=preset)  # type: ignore[arg-type]
    assert res["preset"] == preset and res["mask_iou_mean"] > 0.99


def test_cpp_reports_batch_throughput_and_rejects_unknown_presets(tmp_path):
    import subprocess

    images = _images(tmp_path, 3)
    torch.manual_seed(0)
    deploy = DeployModel(build_sem_model({"arch": "resnet18", "pretrained": False}, 4, 64), 64, 1.0)
    model = export_onnx(deploy, tmp_path / "model.onnx")
    base = [str(BINARY), "--images", str(images), "--out", str(tmp_path / "o.csv")]
    proc = subprocess.run(
        [*base, "--model", str(model), "--batch", "4"], capture_output=True, text=True
    )
    assert proc.returncode == 0 and "onnx batch 4" in proc.stdout and "images/s" in proc.stdout
    proc = subprocess.run([*base, "--preset", "gaussian"], capture_output=True, text=True)
    assert proc.returncode != 0 and "unknown classical preset" in proc.stderr


def test_cpp_fails_when_the_output_cannot_be_written(tmp_path):
    import subprocess

    image, _ = fake_sem(3, np.random.default_rng(0), size=480)
    cv2.imwrite(str(tmp_path / "a.jpg"), image)
    (tmp_path / "list.txt").write_text(str(tmp_path / "a.jpg") + "\n")
    proc = subprocess.run(
        [
            str(BINARY),
            "--images",
            str(tmp_path / "list.txt"),
            "--out",
            str(tmp_path / "missing" / "o.csv"),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0 and "cannot open" in proc.stderr


@pytest.mark.parametrize("content", [None, ""])
def test_cpp_rejects_a_missing_or_empty_image_list(tmp_path, content):
    import subprocess

    images = tmp_path / "list.txt"
    if content is not None:
        images.write_text(content)
    out = tmp_path / "o.csv"
    out.write_text("previous results\n")
    proc = subprocess.run(
        [str(BINARY), "--images", str(images), "--out", str(out)], capture_output=True, text=True
    )
    assert proc.returncode != 0
    assert out.read_text() == "previous results\n", "existing results must not be truncated"


def test_cpp_gate_matches_python(tmp_path):
    import subprocess

    from reliable_adc.sem.gate import Gate, onnx_outputs

    images = _images(tmp_path, 8)
    torch.manual_seed(0)
    net = build_sem_model({"arch": "resnet18", "pretrained": False}, 4, 64)
    model = export_onnx(DeployModel(net, 64, 1.3, with_features=True), tmp_path / "model.onnx")
    rng = np.random.default_rng(2)
    bank_x = np.stack(
        [cv2.resize(fake_sem(c, rng, size=480)[0], (256, 256)) for c in [1, 3, 4, 6] * 5]
    )
    _, bank_f = onnx_outputs(model, bank_x, threads=1)
    mod = _parity_module()
    query = np.stack([mod.python_prepare(p) for p in images.read_text().split()])
    p_q, f_q = onnx_outputs(model, query, threads=1)
    # cut-off and threshold at the medians, so all three routes can occur
    probe = Gate(bank_f / np.linalg.norm(bank_f, axis=1, keepdims=True), 3, 0.0, 0.0)
    gate = Gate(probe.bank, 3, float(np.median(probe.scores(f_q))), float(np.median(p_q.max(1))))
    path = gate.save(tmp_path / "model.gate")

    res = mod.compare(Path(BINARY), images, model, None, repeat=1, gate=path)  # type: ignore[arg-type]
    assert res["max_abs_diff_novelty"] < 1e-5
    assert res["route_agreement"] == 1.0
    assert res["routes_cpp"]["novel"] > 0 and sum(res["routes_cpp"].values()) == 8

    plain = export_onnx(DeployModel(net, 64, 1.3), tmp_path / "plain.onnx")
    proc = subprocess.run(
        [
            str(BINARY),
            "--images",
            str(images),
            "--out",
            str(tmp_path / "o.csv"),
            "--model",
            str(plain),
            "--gate",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0 and "exported with features" in proc.stderr


def _parity_module():
    spec = importlib.util.spec_from_file_location("parity3", ROOT / "scripts/check_cpp_parity.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
