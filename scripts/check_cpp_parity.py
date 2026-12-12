"""Compare the C++ runtime (``sem_infer``) with the Python pipeline on the same images.

Usage:
    python scripts/check_cpp_parity.py --binary cpp/build/sem_infer --images list.txt \
        --model deploy/model.onnx [--run runs/sem/<run>] --out runs/cpp_parity \
        [--preset nlm_s11] [--batch 16]

Checks, per image: the classical mask (IoU between the C++ and Python masks) and,
with ``--model``, the class probabilities from C++ ONNX Runtime against Python ONNX
Runtime and, with ``--run``, against the PyTorch model itself (the reference).
Writes ``parity.json`` with the worst cases and the C++ latency it printed.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from reliable_adc.sem import carinthia
from reliable_adc.sem.classical import PRESETS, dice_iou, segment

CACHE_SIZE = 256


def python_prepare(path: str) -> np.ndarray:
    image = carinthia.load_image(Path(path))
    return cv2.resize(image, (CACHE_SIZE, CACHE_SIZE), interpolation=cv2.INTER_AREA)


def run_binary(
    binary: Path,
    images: Path,
    model: Path | None,
    repeat: int,
    work: Path,
    preset: str = "nlm",
    batch: int = 1,
) -> tuple[list[dict[str, str]], str]:
    masks = work / "masks"
    masks.mkdir(parents=True, exist_ok=True)
    out = work / "cpp.csv"
    cmd = [
        str(binary),
        "--images",
        str(images),
        "--out",
        str(out),
        "--repeat",
        str(repeat),
        "--mask-dir",
        str(masks),
        "--preset",
        preset,
        "--batch",
        str(batch),
    ]
    if model is not None:
        cmd += ["--model", str(model)]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    with out.open() as f:
        return list(csv.DictReader(f)), proc.stdout


def compare(
    binary: Path,
    images: Path,
    model: Path | None,
    run: Path | None,
    repeat: int = 3,
    preset: str = "nlm",
    batch: int = 1,
) -> dict[str, Any]:
    paths = [p for p in images.read_text().splitlines() if p.strip()]
    cfg = PRESETS[preset]
    with tempfile.TemporaryDirectory() as tmp:
        rows, stdout = run_binary(binary, images, model, repeat, Path(tmp), preset, batch)
        prepared = np.stack([python_prepare(p) for p in paths])
        ious = []
        for i, img in enumerate(prepared):
            cpp_mask = cv2.imread(str(Path(tmp) / "masks" / f"{i}.png"), cv2.IMREAD_GRAYSCALE) > 0
            ious.append(dice_iou(segment(img, cfg), cpp_mask)[1])
    result: dict[str, Any] = {
        "preset": preset,
        "n_images": len(paths),
        "mask_iou_mean": float(np.mean(ious)),
        "mask_iou_min": float(np.min(ious)),
        "mask_identical_share": float(np.mean(np.isclose(ious, 1.0))),
        "cpp_stdout": stdout.strip().splitlines(),
    }
    if model is not None:
        import onnxruntime as ort

        cpp = np.array(
            [[float(r[k]) for k in r if k.startswith("p") and k[1:].isdigit()] for r in rows]
        )
        opts = ort.SessionOptions()
        # Explicit thread counts stop ORT pinning threads to every core of a
        # shared node, which fails inside a CPU-limited batch job.
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(
            str(model), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        py_ort = sess.run(None, {sess.get_inputs()[0].name: prepared})[0]
        result["max_abs_diff_cpp_vs_python_ort"] = float(np.abs(cpp - py_ort).max())
        result["argmax_agreement_cpp_vs_python_ort"] = float(
            (cpp.argmax(1) == py_ort.argmax(1)).mean()
        )
        if run is not None:
            import torch

            from reliable_adc.config import load_config
            from reliable_adc.sem.data import CLASS_NAMES
            from reliable_adc.sem.export import DeployModel
            from reliable_adc.sem.models import build_sem_model

            meta = json.loads(model.with_suffix(".json").read_text())
            cfg = load_config(run / "config.yaml")
            net = build_sem_model(
                {**cfg["model"], "pretrained": False}, len(CLASS_NAMES), meta["image_size"]
            )
            net.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
            with torch.no_grad():
                ref = DeployModel(net, meta["image_size"], meta["temperature"])(
                    torch.from_numpy(prepared)
                ).numpy()
            result["max_abs_diff_cpp_vs_pytorch"] = float(np.abs(cpp - ref).max())
            result["argmax_agreement_cpp_vs_pytorch"] = float(
                (cpp.argmax(1) == ref.argmax(1)).mean()
            )
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--binary", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--run", type=Path, default=None)
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--preset", choices=sorted(PRESETS), default="nlm")
    ap.add_argument("--batch", type=int, default=1, help="also time ONNX on batches of N")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    result = compare(
        args.binary, args.images, args.model, args.run, args.repeat, args.preset, args.batch
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "parity.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
