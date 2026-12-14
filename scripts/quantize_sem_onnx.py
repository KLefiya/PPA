"""Quantize exported SEM classifiers to INT8 and measure accuracy, calibration and speed.

Usage:
    python scripts/quantize_sem_onnx.py --data data/processed/carinthia_256.npz \
        --out runs/sem_quant \
        dinov2=deploy/dinov2_f0.onnx resnet50=deploy/resnet50_f0.onnx

Each ``NAME=MODEL.onnx`` is an export from ``scripts/export_sem_onnx.py``; its
``.json`` names the run, whose ``logits.npz`` gives the fold's validation and test
images. Static quantization calibrates on ``--n-calib`` of the run's training
images. For FP32 and each INT8 mode (dynamic, static, static_safe) the script reports test accuracy,
macro-F1, ECE, agreement with FP32, selective risk at the ``--target`` with the FP32
threshold reused and refitted, file size, and single-thread latency per batch size.
Writes ``quant.json`` and ``quant.md``; the INT8 models go next to the FP32 one,
each with a copy of its ``.json`` sidecar.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from reliable_adc.sem.data import load_arrays
from reliable_adc.sem.quantize import MODES, compare, latency, predict, quantize
from reliable_adc.sem.reliability import split_validation


def evaluate(
    model: Path,
    x: np.ndarray,
    n_calib: int,
    target: float,
    batches: list[int],
    threads: int,
    seed: int = 0,
) -> dict[str, Any]:
    meta = json.loads(model.with_suffix(".json").read_text())
    run = Path(meta["run"])
    with np.load(run / "logits.npz") as z:
        val_i, y_val, test_i, y_test = z["val_index"], z["val_y"], z["test_index"], z["test_y"]
    with np.load(run / "features.npz") as z:
        train_i = np.asarray(z["train_index"], dtype=np.int64)
    rng = np.random.default_rng(seed)
    calib = x[np.sort(rng.choice(train_i, min(n_calib, len(train_i)), replace=False))]

    paths = {"fp32": model}
    for mode in MODES:
        out = model.with_name(f"{model.stem}.int8_{mode}.onnx")
        paths[f"int8_{mode}"] = quantize(model, out, mode, calib)
        # same run, temperature and outputs: downstream tools (the gate builder)
        # read the sidecar of whichever model file they are given
        out.with_suffix(".json").write_text(json.dumps({**meta, "quantization": mode}, indent=2))
    probas = {
        k: (predict(p, x[val_i], threads), predict(p, x[test_i], threads)) for k, p in paths.items()
    }
    _, half = split_validation(y_val)
    result = compare(probas, y_val, y_test, half, target)
    for k, p in paths.items():
        result[k]["size_mb"] = p.stat().st_size / 2**20
        result[k]["latency_1thread"] = {
            str(b): latency(p, x[test_i[:32]], b, threads=1) for b in batches
        }
    return {"run": str(run), "n_val": len(y_val), "n_test": len(y_test), "variants": result}


def _table(results: dict[str, Any], batches: list[int], target: float) -> str:
    lat = " | ".join(f"ms/img b{b}" for b in batches)
    lines = [
        f"Selective prediction at a {target:.0%} target: FP32 threshold reused vs refitted "
        "on the variant's own validation outputs. Latency: one thread.",
        "",
        f"| model | variant | MB | acc. | macro-F1 | ECE | agree w/ FP32 | max Δp "
        f"| risk (FP32 thr.) | cov. (FP32 thr.) | risk (own) | cov. (own) | {lat} |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|" + "---|" * len(batches),
    ]
    for name, r in results.items():
        for v, m in r["variants"].items():
            a, b = m["selective_fp32_threshold"], m["selective_own_threshold"]
            ms = " | ".join(
                f"{m['latency_1thread'][str(bs)]['ms_per_batch'] / bs:.1f}" for bs in batches
            )
            lines.append(
                f"| {name} | {v} | {m['size_mb']:.1f} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} "
                f"| {m['ece']:.4f} | {m['argmax_agreement']:.4f} | {m['max_abs_diff']:.3f} "
                f"| {a['risk']:.4f} | {a['coverage']:.3f} | {b['risk']:.4f} | {b['coverage']:.3f} "
                f"| {ms} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("models", nargs="+", help="NAME=path/to/model.onnx")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-calib", type=int, default=256)
    ap.add_argument("--target", type=float, default=0.01)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--threads", type=int, default=4, help="for the accuracy pass")
    args = ap.parse_args(argv)

    x = load_arrays(args.data).x
    results = {}
    for spec in args.models:
        name, _, path = spec.partition("=")
        results[name] = evaluate(
            Path(path), x, args.n_calib, args.target, args.batches, args.threads
        )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "quant.json").write_text(json.dumps(results, indent=2))
    text = _table(results, args.batches, args.target)
    (args.out / "quant.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
