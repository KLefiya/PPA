"""INT8 post-training quantization of an exported SEM classifier, and what it costs.

Two ONNX Runtime recipes are compared with the FP32 export:

* **dynamic**: weights of MatMul/Gemm stored as int8, activations quantized on the
  fly per batch. No calibration data; the usual choice for transformers. Convolutions
  stay in float, so for a CNN this touches only the classifier head.
* **static**: QDQ format, per-channel int8 weights and activation ranges fixed from
  calibration images (training images only, so the test fold stays untouched).
* **static_safe**: static, but the first convolution and the final linear layer stay
  in float and activation ranges use the 99.999th percentile instead of min/max.
  The stem sees the raw image range and the head writes the logits that the
  confidence threshold reads, so these two layers carry most of the quantization
  error that matters for routing; percentile ranges stop a few outlier activations
  from stretching the int8 grid.

Only Conv, MatMul and Gemm are quantized (static). The resize, normalisation, temperature
and softmax at the ends of the graph stay in float, so calibrated probabilities keep
their meaning. Quantization changes the probabilities, so a confidence threshold
chosen on FP32 outputs is not automatically valid for the INT8 model: the
comparison reports both the FP32 threshold reused and a threshold refitted on the
INT8 model's own validation outputs.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from reliable_adc.metrics import ece, macro_f1
from reliable_adc.uncertainty.selective import threshold_for_risk

QUANT_OPS = ["Conv", "MatMul", "Gemm"]
# Dynamic quantization leaves convolutions in float: ConvInteger with int8 weights
# has no CPU kernel in ONNX Runtime 1.18 (the oldest
# release the deploy extra allows) and is slow where it exists.
DYNAMIC_OPS = ["MatMul", "Gemm"]
MODES = ("dynamic", "static", "static_safe")
PERCENTILE = 99.999


class _Reader:
    """Calibration batches for ``quantize_static``."""

    def __init__(self, name: str, images: np.ndarray, batch: int = 16) -> None:
        self._batches = iter([{name: images[i : i + batch]} for i in range(0, len(images), batch)])

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._batches, None)


def _session(path: Path, threads: int):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    # explicit counts: ORT otherwise pins a thread per core of a shared node
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def quantize(fp32: Path, out: Path, mode: str, calibration: np.ndarray | None = None) -> Path:
    """Write an INT8 copy of ``fp32`` to ``out`` (``calibration`` needed for static)."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    out.parent.mkdir(parents=True, exist_ok=True)
    src = _strip_value_info(fp32, out.with_suffix(".prep.onnx"))
    try:
        _quantize(src, out, mode, calibration)
    finally:
        src.unlink(missing_ok=True)
    return out


def _strip_value_info(fp32: Path, tmp: Path) -> Path:
    """Copy of ``fp32`` without intermediate shape annotations.

    The torch.export-based exporter records shapes from the example batch for
    some intermediates, which the quantizer's strict shape inference rejects
    against the dynamic batch; dropping them lets inference recompute them.
    """
    import onnx

    m = onnx.load(str(fp32))
    del m.graph.value_info[:]
    onnx.save(m, str(tmp))
    return tmp


def boundary_nodes(path: Path) -> list[str]:
    """Names of the first and last quantizable nodes of ``path`` in graph order.

    For a CNN classifier these are the stem convolution and the logit layer.
    """
    import onnx

    nodes = [n for n in onnx.load(str(path)).graph.node if n.op_type in QUANT_OPS]
    if not nodes:
        return []
    names = [nodes[0].name, nodes[-1].name]
    if not all(names):
        raise ValueError("quantizable nodes must be named to be excluded")
    return list(dict.fromkeys(names))


def _quantize(src: Path, out: Path, mode: str, calibration: np.ndarray | None) -> None:
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_dynamic,
        quantize_static,
    )

    if mode == "dynamic":
        quantize_dynamic(
            str(src), str(out), weight_type=QuantType.QInt8, op_types_to_quantize=DYNAMIC_OPS
        )
        return
    if mode not in ("static", "static_safe"):
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    if calibration is None or len(calibration) == 0:
        raise ValueError("static quantization needs calibration images")
    name = _session(src, 1).get_inputs()[0].name
    safe = mode == "static_safe"
    quantize_static(
        str(src),
        str(out),
        _Reader(name, calibration),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=QUANT_OPS,
        nodes_to_exclude=boundary_nodes(src) if safe else None,
        calibrate_method=CalibrationMethod.Percentile if safe else CalibrationMethod.MinMax,
        extra_options={"CalibPercentile": PERCENTILE} if safe else None,
    )


def predict(path: Path, images: np.ndarray, threads: int = 4, batch: int = 32) -> np.ndarray:
    sess = _session(path, threads)
    name = sess.get_inputs()[0].name
    return np.concatenate(
        [sess.run(None, {name: images[i : i + batch]})[0] for i in range(0, len(images), batch)]
    )


def latency(
    path: Path, images: np.ndarray, batch: int, threads: int = 1, repeat: int = 10
) -> dict[str, float]:
    """Median ms per batch and images per second, after one warm-up run."""
    sess = _session(path, threads)
    name = sess.get_inputs()[0].name
    x = np.resize(images, (batch, *images.shape[1:]))
    sess.run(None, {name: x})
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        sess.run(None, {name: x})
        times.append(time.perf_counter() - t0)
    ms = float(np.median(times) * 1e3)
    return {"ms_per_batch": ms, "images_per_s": batch / (ms / 1e3)}


def selective(p_test: np.ndarray, y_test: np.ndarray, t: float) -> dict[str, float]:
    """Coverage and error rate of the test images whose confidence reaches ``t``."""
    keep = p_test.max(1) >= t
    wrong = p_test.argmax(1) != y_test
    return {
        "threshold": float(t),
        "coverage": float(keep.mean()),
        "risk": float(wrong[keep].mean()) if keep.any() else 0.0,
    }


def compare(
    probas: dict[str, tuple[np.ndarray, np.ndarray]],
    y_val: np.ndarray,
    y_test: np.ndarray,
    threshold_half: np.ndarray,
    target: float = 0.01,
    reference: str = "fp32",
) -> dict[str, dict[str, Any]]:
    """Accuracy, calibration, agreement and selective risk per variant.

    ``probas[name] = (val, test)`` probabilities; ``threshold_half`` indexes the
    validation images the confidence threshold is fitted on (the half the
    temperature was not fitted on).
    """
    ref_val, ref_test = probas[reference]
    h = threshold_half

    def fit(p: np.ndarray) -> float:
        return threshold_for_risk(p[h].max(1), p[h].argmax(1) == y_val[h], target)

    t_ref = fit(ref_val)
    out: dict[str, dict[str, Any]] = {}
    for name, (pv, pt) in probas.items():
        out[name] = {
            "accuracy": float((pt.argmax(1) == y_test).mean()),
            "macro_f1": macro_f1(y_test, pt.argmax(1), pt.shape[1]),
            "ece": ece(y_test, pt),
            "argmax_agreement": float((pt.argmax(1) == ref_test.argmax(1)).mean()),
            "max_abs_diff": float(np.abs(pt - ref_test).max()),
            "mean_abs_diff": float(np.abs(pt - ref_test).mean()),
            "selective_fp32_threshold": selective(pt, y_test, t_ref),
            "selective_own_threshold": selective(pt, y_test, fit(pv)),
        }
    return out
