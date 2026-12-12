"""Trade segmentation quality for speed in the classical SEM pipeline (CPU).

Usage:
    python scripts/classical_speed_sweep.py --data data/processed/carinthia_256.npz \
        --out runs/sem_classical_speed --n-jobs 8

For every denoising preset in ``reliable_adc.sem.classical.PRESETS`` the script
segments all images and reports Dice and IoU against the Carinthia-S masks (images
with a defect), the empty-prediction rate on empty masks, mean IoU with the default
(``nlm``) masks, and single-thread milliseconds per image for the whole ``segment``
call, timed on ``--n-time`` images. Writes ``speed.json`` and ``speed.md``.
Downstream classification is checked with ``run_sem_classical.py --preset``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from joblib import Parallel, delayed

from reliable_adc.sem.classical import PRESETS, ClassicalConfig, dice_iou, segment
from reliable_adc.sem.data import load_arrays


def ms_per_image(images: np.ndarray, cfg: ClassicalConfig) -> float:
    """Median single-thread time of ``segment`` per image, after one warm-up call."""
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        segment(images[0], cfg)
        times = []
        for im in images:
            t0 = time.perf_counter()
            segment(im, cfg)
            times.append(time.perf_counter() - t0)
    finally:
        cv2.setNumThreads(threads)
    return float(np.median(times) * 1e3)


def _masks(x: np.ndarray, cfg: ClassicalConfig, n_jobs: int) -> np.ndarray:
    return np.stack(Parallel(n_jobs=n_jobs)(delayed(segment)(im, cfg) for im in x))


def sweep(
    x: np.ndarray, true: np.ndarray | None, n_time: int, n_jobs: int, seed: int = 0
) -> dict[str, dict[str, Any]]:
    timed = x[np.random.default_rng(seed).choice(len(x), min(n_time, len(x)), replace=False)]
    ref = _masks(x, PRESETS["nlm"], n_jobs)
    out: dict[str, dict[str, Any]] = {}
    for name, cfg in PRESETS.items():
        pred = ref if name == "nlm" else _masks(x, cfg, n_jobs)
        agree = [dice_iou(p, q)[1] for p, q in zip(pred, ref, strict=True)]
        r: dict[str, Any] = {
            "ms_per_image": ms_per_image(timed, cfg),
            "iou_vs_nlm": float(np.mean(agree)),
        }
        if true is not None:
            has = true.reshape(len(true), -1).any(1)
            scores = np.array([dice_iou(p, t) for p, t in zip(pred, true, strict=True)])
            empty = ~pred.reshape(len(pred), -1).any(1)
            r["dice_defect_images"] = float(scores[has, 0].mean())
            r["iou_defect_images"] = float(scores[has, 1].mean())
            r["empty_pred_on_empty_masks"] = float(empty[~has].mean()) if (~has).any() else None
        out[name] = r
    base = out["nlm"]["ms_per_image"]
    for r in out.values():
        r["speedup_vs_nlm"] = base / r["ms_per_image"]
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-time", type=int, default=200)
    ap.add_argument("--n-jobs", type=int, default=1)
    args = ap.parse_args(argv)

    arrays = load_arrays(args.data)
    res = sweep(arrays.x, arrays.mask, args.n_time, args.n_jobs)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "speed.json").write_text(json.dumps(res, indent=2))

    def f(v: Any, fmt: str) -> str:
        return "–" if v is None else f"{v:{fmt}}"

    lines = [
        "Single-thread ms per image for the whole segmentation; Dice/IoU on images with a "
        "defect mask; IoU vs nlm = agreement with the default masks.",
        "",
        "| preset | ms/img | speed-up | Dice | IoU | empty pred. on empty masks | IoU vs nlm |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in res.items():
        lines.append(
            f"| {name} | {r['ms_per_image']:.1f} | {r['speedup_vs_nlm']:.1f}x "
            f"| {f(r.get('dice_defect_images'), '.3f')} | {f(r.get('iou_defect_images'), '.3f')} "
            f"| {f(r.get('empty_pred_on_empty_masks'), '.3f')} | {r['iou_vs_nlm']:.3f} |"
        )
    text = "\n".join(lines) + "\n"
    (args.out / "speed.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
