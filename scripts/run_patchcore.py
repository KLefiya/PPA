"""Reference-free inspection on DeepPCB with a PatchCore-style memory, vs template comparison.

The memory bank holds patch features of the *templates* (defect-free images) of the
training pairs; test templates are never seen, except as defect-free negatives for
the image-level AUROC. Each test image gets the same simulated misalignment and
illumination drift as in ``run_refcompare.py`` (same seeds), but nothing is
registered: ground-truth boxes are moved into the perturbed image's coordinates
with the known transform instead, and the border margin is applied in template
coordinates (detection centres are mapped back), so the scored defects are the
same at every level and for both methods. Detections are scored with the same matching,
box-size convention and border margin as template comparison.

The detection threshold and minimum area are tuned for hit-F1 on the first
``--tune`` training pairs (mild level), whose templates are kept out of the bank.

Usage:
    python scripts/run_patchcore.py --root data/raw/DeepPCB/PCBData --out runs/patchcore \
        --device cuda --tune 100

Writes ``results.json`` and ``summary.md``.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from reliable_adc.inspection import deeppcb, perturb
from reliable_adc.inspection.evaluate import central, expand_boxes, score_image, summarise
from reliable_adc.inspection.patchcore import (
    PatchCore,
    PatchEmbedder,
    detections_from_map,
    warp_boxes,
)
from reliable_adc.sem.reliability import auroc

log = logging.getLogger("run_patchcore")
MARGIN = 24  # as run_refcompare.py
QUANTILES = (0.99, 0.995, 0.998, 0.999, 0.9995, 0.9999)
MIN_AREAS = (10, 20, 40, 80)


def perturbed(
    pair: deeppcb.Pair, level: str, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Moved test image, the scored ground truth in moved coordinates, its labels, and
    the map from moved back to template coordinates.

    The border margin is applied in template coordinates, as in template comparison,
    so every level and both methods are scored on the same defects.
    """
    _, test, gt, labels = deeppcb.load_pair(pair)
    rng = np.random.default_rng([seed, int(pair.sample_id), perturb.LEVELS.index(level)])
    moved, m = perturb.apply(test, perturb.sample_misalignment(rng, level), rng)
    keep = central(gt, test.shape, MARGIN)
    return moved, warp_boxes(gt[keep], m), labels[keep], cv2.invertAffineTransform(m)


def in_region(boxes: np.ndarray, back: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Detections (moved coordinates) whose centre falls inside the scored template region."""
    return central(warp_boxes(boxes, back), shape, MARGIN)


def tune(
    model: PatchCore, pairs: list[deeppcb.Pair], seed: int, batch: int
) -> tuple[float, int, list[dict[str, Any]]]:
    """Threshold (a quantile of tuning-map values) and min area by hit-F1."""
    data = [perturbed(p, "mild", seed) for p in pairs]
    maps = model.score(np.stack([d[0] for d in data]), batch)
    values = np.quantile(maps[:, ::4, ::4], QUANTILES)
    table = []
    for q, t in zip(QUANTILES, values, strict=True):
        for a in MIN_AREAS:
            found = tp = n_det = n_gt = 0
            for amap, (img, gt, _, back) in zip(maps, data, strict=True):
                boxes, _ = detections_from_map(amap, float(t), a)
                boxes = boxes[in_region(boxes, back, img.shape)]
                r = score_image(boxes, np.ones(len(boxes)), gt, np.zeros(len(gt), int))
                found, tp = found + int(r.found_hit.sum()), tp + int(r.tp_hit.sum())
                n_det, n_gt = n_det + len(boxes), n_gt + len(gt)
            p = tp / n_det if n_det else 0.0
            rec = found / max(n_gt, 1)
            f1 = 2 * p * rec / (p + rec) if p + rec else 0.0
            table.append({"quantile": q, "threshold": float(t), "min_area": a, "f1_hit": f1})
    best = max(table, key=lambda r: r["f1_hit"])
    return best["threshold"], best["min_area"], table


def evaluate(
    model: PatchCore,
    pairs: list[deeppcb.Pair],
    levels: list[str],
    threshold: float,
    min_area: int,
    min_box: tuple[float, float] | None,
    seed: int,
    batch: int,
) -> list[dict[str, Any]]:
    entries = []
    for level in levels:
        results, seconds = [], []
        for i in range(0, len(pairs), batch):
            data = [perturbed(p, level, seed) for p in pairs[i : i + batch]]
            t0 = time.perf_counter()
            maps = model.score(np.stack([d[0] for d in data]), batch)
            seconds.append((time.perf_counter() - t0) / len(data))
            for amap, (img, gt, labels, back) in zip(maps, data, strict=True):
                boxes, scores = detections_from_map(amap, threshold, min_area)
                inside = in_region(boxes, back, img.shape)
                boxes = expand_boxes(boxes[inside], min_box, img.shape)
                results.append(score_image(boxes, scores[inside], gt, labels))
        entries.append(
            {
                "level": level,
                "metrics": summarise(results, len(deeppcb.CLASSES)),
                "seconds_per_image": float(np.mean(seconds)),
            }
        )
    return entries


def image_auroc(model: PatchCore, pairs: list[deeppcb.Pair], batch: int) -> float:
    """Unperturbed defect test images vs their never-seen templates, by peak score."""

    def peaks(paths: list[Path]) -> np.ndarray:
        return np.concatenate(
            [
                model.score(
                    np.stack([deeppcb.load_gray(p) for p in paths[i : i + batch]]), batch
                ).max(axis=(1, 2))
                for i in range(0, len(paths), batch)
            ]
        )

    normal = peaks([p.template_path for p in pairs])
    defect = peaks([p.test_path for p in pairs])
    y = np.r_[np.zeros(len(normal)), np.ones(len(defect))]
    return auroc(np.r_[normal, defect], y)


def summary_markdown(res: dict[str, Any]) -> str:
    lines = [
        f"PatchCore ({res['arch']}, bank {res['n_bank']} patches from {res['n_bank_images']} "
        f"training templates); threshold {res['threshold']:.3f}, min area {res['min_area']} "
        f"(tuned on {res['n_tune']} held-out training pairs). Image-level AUROC (defect test "
        f"image vs unseen template, level none): {res['image_auroc']:.3f}.",
        "",
        "| level | recall (hit) | precision (hit) | false alarms / image | F1 (hit) "
        "| F1 (IoU>0.33)* | AP (IoU>0.33)* | ms / image |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for e in res["levels"]:
        m = e["metrics"]
        lines.append(
            f"| {e['level']} | {m['recall_hit']:.3f} | {m['precision_hit']:.3f} "
            f"| {m['false_alarms_per_image']:.2f} | {m['f1_hit']:.3f} | {m['f1_iou']:.3f} "
            f"| {m['ap_iou']:.3f} | {1000 * e['seconds_per_image']:.0f} |"
        )
    lines += [
        "",
        "\\* detections grown to the median annotated box size, as for template comparison.",
        "",
        "Recall (hit) by class:",
        "",
        "| level | " + " | ".join(deeppcb.CLASSES) + " |",
        "|---" * (len(deeppcb.CLASSES) + 1) + "|",
    ]
    for e in res["levels"]:
        cells = " | ".join(f"{v:.3f}" for v in e["metrics"]["recall_hit_by_class"])
        lines.append(f"| {e['level']} | {cells} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="DeepPCB PCBData folder")
    ap.add_argument("--list", default="test.txt")
    ap.add_argument("--train-list", default="trainval.txt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--levels", nargs="+", default=list(perturb.LEVELS))
    ap.add_argument("--arch", default="wide_resnet50_2", choices=["wide_resnet50_2", "resnet18"])
    ap.add_argument("--no-pretrained", action="store_true", help="random weights (tests only)")
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--coreset", type=int, default=10000)
    ap.add_argument("--presample", type=int, default=200000)
    ap.add_argument("--tune", type=int, default=100)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N test pairs")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    train = deeppcb.read_list(args.root, args.train_list)
    tune_pairs, bank_pairs = train[: args.tune], train[args.tune :]
    test = deeppcb.read_list(args.root, args.list)[: args.limit]
    embedder = PatchEmbedder(args.arch, not args.no_pretrained, args.dim, args.seed)
    model = PatchCore(embedder, args.device)
    t0 = time.perf_counter()
    model.fit(
        np.stack([deeppcb.load_gray(p.template_path) for p in bank_pairs]),
        args.coreset,
        args.presample,
        args.batch,
        args.seed,
    )
    fit_s = time.perf_counter() - t0
    log.info("bank: %d patches from %d templates (%.0f s)", model.n_bank, len(bank_pairs), fit_s)
    threshold, min_area, table = tune(model, tune_pairs, args.seed, args.batch)
    log.info("tuned threshold %.4f, min area %d", threshold, min_area)
    min_box = deeppcb.median_box_size(train)
    levels = evaluate(model, test, args.levels, threshold, min_area, min_box, args.seed, args.batch)
    res: dict[str, Any] = {
        "arch": args.arch,
        "n_bank": model.n_bank,
        "n_bank_images": len(bank_pairs),
        "n_tune": len(tune_pairs),
        "fit_seconds": fit_s,
        "threshold": threshold,
        "min_area": min_area,
        "tuning": table,
        "image_auroc": image_auroc(model, test, args.batch),
        "levels": levels,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(res, indent=2))
    text = summary_markdown(res)
    (args.out / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
