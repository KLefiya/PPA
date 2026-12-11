"""Reference-comparison inspection on DeepPCB under simulated misalignment.

For every test pair, the test image is perturbed at each level (``none``, ``mild``,
``strong``: sub-pixel shift, rotation, gain/offset, blur, noise), registered back to
the template with each method (``none``, ``phase``, ``ecc``), compared, and scored.

Usage:
    python scripts/run_refcompare.py --root data/raw/DeepPCB/PCBData --list test.txt \
        --out runs/refcompare --n-jobs 8

Writes ``results.json`` (one entry per level x registration, with detection metrics,
registration error and time per image) and ``summary.md``.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from joblib import Parallel, delayed

from reliable_adc.inspection import deeppcb, perturb, register
from reliable_adc.inspection.detect import DetectorConfig, detect
from reliable_adc.inspection.evaluate import central, expand_boxes, score_image, summarise

log = logging.getLogger("run_refcompare")

# Ignore a border wider than the largest simulated displacement (10 px shift plus
# about 11 px from a 2 degree rotation at the corner of a 640 px tile), so every
# level and method is scored on the same region.
MARGIN = 24


def median_box_size(pairs: list[deeppcb.Pair]) -> tuple[float, float]:
    """Median width and height of annotated boxes (estimated on the training list)."""
    sizes = np.concatenate(
        [deeppcb.parse_annotation(p.annotation_path.read_text())[0] for p in pairs]
    )
    return float(np.median(sizes[:, 2] - sizes[:, 0])), float(np.median(sizes[:, 3] - sizes[:, 1]))


def process_pair(
    pair: deeppcb.Pair,
    levels: list[str],
    methods: list[str],
    cfg: DetectorConfig,
    seed: int,
    min_box: tuple[float, float] | None = None,
) -> list[dict[str, Any]]:
    template, test, gt, labels = deeppcb.load_pair(pair)
    keep = central(gt, template.shape, MARGIN)
    gt, labels = gt[keep], labels[keep]
    rows = []
    for level in levels:
        # One draw per (pair, level), shared by all methods, so methods see the same input.
        # Seeded by the level's fixed position in LEVELS, not in ``levels``, so a run
        # over a subset or a reordering of levels sees the same perturbations.
        rng = np.random.default_rng([seed, int(pair.sample_id), perturb.LEVELS.index(level)])
        mis = perturb.sample_misalignment(rng, level)
        moved, true_warp = perturb.apply(test, mis, rng)
        for method in methods:
            t0 = time.perf_counter()
            warp = register.estimate(template, moved, method)
            aligned = register.align(moved, warp)
            t_reg = time.perf_counter() - t0
            dets = detect(template, aligned, cfg)
            t_total = time.perf_counter() - t0
            inside = central(dets.boxes, template.shape, MARGIN)
            boxes = expand_boxes(dets.boxes[inside], min_box, template.shape)
            rows.append(
                {
                    "level": level,
                    "method": method,
                    "result": score_image(boxes, dets.scores[inside], gt, labels),
                    "reg_error_px": register.warp_error(warp, true_warp, template.shape),
                    "seconds_registration": t_reg,
                    "seconds_total": t_total,
                }
            )
    return rows


TUNE_GRID = {"tolerance": (1, 2), "min_area": (5, 10, 20), "open_radius": (0, 1)}


def _tune_pair(
    pair: deeppcb.Pair, configs: list[DetectorConfig], seed: int
) -> tuple[int, list[tuple[int, int, int]]]:
    """Defects on one pair, and per config (defects found, detections on a defect, detections)."""
    template, test, gt, _ = deeppcb.load_pair(pair)
    gt = gt[central(gt, template.shape, MARGIN)]
    # Same draw as the main run uses for this pair at the "mild" level.
    rng = np.random.default_rng([seed, int(pair.sample_id), perturb.LEVELS.index("mild")])
    moved, _ = perturb.apply(test, perturb.sample_misalignment(rng, "mild"), rng)
    aligned = register.align(moved, register.estimate(template, moved, "ecc"))
    out = []
    for cfg in configs:
        dets = detect(template, aligned, cfg)
        boxes = dets.boxes[central(dets.boxes, template.shape, MARGIN)]
        res = score_image(boxes, np.ones(len(boxes)), gt, np.zeros(len(gt), int))
        out.append((int(res.found_hit.sum()), int(res.tp_hit.sum()), len(boxes)))
    return len(gt), out


def tune(
    pairs: list[deeppcb.Pair], seed: int, n_jobs: int
) -> tuple[DetectorConfig, list[dict[str, Any]]]:
    """Pick detector parameters by hit-F1 on training pairs (mild misalignment, ECC)."""
    configs = [
        DetectorConfig(tolerance=t, min_area=a, open_radius=o)
        for t in TUNE_GRID["tolerance"]
        for a in TUNE_GRID["min_area"]
        for o in TUNE_GRID["open_radius"]
    ]
    per_pair = Parallel(n_jobs=n_jobs)(delayed(_tune_pair)(p, configs, seed) for p in pairs)
    n_gt = max(sum(n for n, _ in per_pair), 1)
    table: list[dict[str, Any]] = []
    for i, cfg in enumerate(configs):
        found = sum(r[i][0] for _, r in per_pair)
        tp = sum(r[i][1] for _, r in per_pair)
        n_det = sum(r[i][2] for _, r in per_pair)
        precision = tp / n_det if n_det else 0.0
        recall = found / n_gt
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        table.append(
            {"config": asdict(cfg), "recall_hit": recall, "precision_hit": precision, "f1_hit": f1}
        )
    best = max(range(len(configs)), key=lambda i: table[i]["f1_hit"])
    return configs[best], table


def summary_markdown(entries: list[dict[str, Any]]) -> str:
    lines = [
        "| level | registration | reg. error px (median / p95) | recall (hit) | precision (hit) "
        "| false alarms / image | F1 (IoU>0.33)* | AP (IoU>0.33)* | ms / image |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for e in entries:
        m = e["metrics"]
        lines.append(
            f"| {e['level']} | {e['method']} | {e['reg_error_px']['median']:.2f} / "
            f"{e['reg_error_px']['p95']:.2f} | {m['recall_hit']:.3f} | {m['precision_hit']:.3f} | "
            f"{m['false_alarms_per_image']:.2f} | {m['f1_iou']:.3f} | {m['ap_iou']:.3f} | "
            f"{1000 * e['seconds_total']['mean']:.0f} |"
        )
    lines += [
        "",
        "\\* detections grown about their centre to the median annotated box size of the "
        "training list before IoU matching (annotators drew loose boxes).",
    ]
    lines += ["", "Recall (hit) by class:", ""]
    lines.append("| level | registration | " + " | ".join(deeppcb.CLASSES) + " |")
    lines.append("|---" * (len(deeppcb.CLASSES) + 2) + "|")
    for e in entries:
        cells = " | ".join(f"{v:.3f}" for v in e["metrics"]["recall_hit_by_class"])
        lines.append(f"| {e['level']} | {e['method']} | {cells} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="DeepPCB PCBData folder")
    ap.add_argument("--list", default="test.txt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--levels", nargs="+", default=list(perturb.LEVELS))
    ap.add_argument("--methods", nargs="+", default=list(register.METHODS))
    ap.add_argument("--tolerance", type=int, default=DetectorConfig.tolerance)
    ap.add_argument("--min-area", type=int, default=DetectorConfig.min_area)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N pairs")
    ap.add_argument(
        "--train-list",
        default="trainval.txt",
        help="training pairs: box-size convention and, with --tune, detector parameters",
    )
    ap.add_argument("--tune", type=int, default=0, help="tune on the first N training pairs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=1)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    pairs = deeppcb.read_list(args.root, args.list)[: args.limit]
    cfg = DetectorConfig(tolerance=args.tolerance, min_area=args.min_area)
    min_box: tuple[float, float] | None = None
    tuning: list[dict[str, Any]] = []
    if (args.root / args.train_list).exists():
        train_pairs = deeppcb.read_list(args.root, args.train_list)
        min_box = median_box_size(train_pairs)
        log.info("median annotated box %.1f x %.1f px (from %s)", *min_box, args.train_list)
        if args.tune:
            cfg, tuning = tune(train_pairs[: args.tune], args.seed, args.n_jobs)
            log.info("tuned detector: %s", cfg)
    log.info("%d pairs, levels=%s, methods=%s", len(pairs), args.levels, args.methods)
    per_pair = Parallel(n_jobs=args.n_jobs)(
        delayed(process_pair)(p, args.levels, args.methods, cfg, args.seed, min_box) for p in pairs
    )
    rows = [r for pair_rows in per_pair for r in pair_rows]

    entries = []
    for level in args.levels:
        for method in args.methods:
            sel = [r for r in rows if r["level"] == level and r["method"] == method]
            err = np.array([r["reg_error_px"] for r in sel])
            entries.append(
                {
                    "level": level,
                    "method": method,
                    "metrics": summarise([r["result"] for r in sel], len(deeppcb.CLASSES)),
                    "reg_error_px": {
                        "mean": float(err.mean()),
                        "median": float(np.median(err)),
                        "p95": float(np.percentile(err, 95)),
                    },
                    "seconds_registration": {
                        "mean": float(np.mean([r["seconds_registration"] for r in sel]))
                    },
                    "seconds_total": {"mean": float(np.mean([r["seconds_total"] for r in sel]))},
                }
            )
            log.info("%s/%s: %s", level, method, entries[-1]["metrics"])

    args.out.mkdir(parents=True, exist_ok=True)
    payload = {
        "list": args.list,
        "n_pairs": len(pairs),
        "margin_px": MARGIN,
        "detector": asdict(cfg),
        "min_box_wh": min_box,
        "tuning": tuning,
        "classes": list(deeppcb.CLASSES),
        "seed": args.seed,
        "entries": entries,
    }
    (args.out / "results.json").write_text(json.dumps(payload, indent=2))
    (args.out / "summary.md").write_text(summary_markdown(entries))
    print(summary_markdown(entries))


if __name__ == "__main__":
    main()
