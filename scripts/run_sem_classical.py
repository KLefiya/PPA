"""Classical SEM baseline: threshold segmentation + hand-crafted features + LightGBM.

Usage:
    python scripts/run_sem_classical.py --data data/processed/carinthia_256.npz \
        --folds data/processed/carinthia_folds.npz --out runs/sem/classical --n-jobs 8 \
        [--preset nlm_s11]

``--preset`` picks the denoising settings (``reliable_adc.sem.classical.PRESETS``).

Per fold, writes ``fold<k>/logits.npz`` (log-probabilities for val, test and the
novel rare-class images; the same keys as the CNN runs plus ``novel_*``, read by the
SEM reliability script rather than the wafer-map ``evaluate_uncertainty.py``) and
``fold<k>/metrics.json``. Also ``results.json`` and ``summary.md`` with mean ± std
over folds, plus threshold-segmentation Dice against Carinthia-S masks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from joblib import Parallel, delayed

from reliable_adc.baselines.classical import fit_predict
from reliable_adc.metrics import classification_report
from reliable_adc.sem.classical import FEATURE_NAMES, PRESETS, ClassicalConfig, dice_iou, extract
from reliable_adc.sem.data import CLASS_NAMES, load_arrays, load_folds

log = logging.getLogger("run_sem_classical")
_EPS = 1e-12


def images_identity(x: np.ndarray, names: np.ndarray, cfg: ClassicalConfig) -> str:
    """Hash of the images, their order, names and the pipeline settings.

    A cache therefore never outlives its data or its configuration (it still does
    not see code changes inside the pipeline: move the cache aside after those).
    """
    h = hashlib.blake2b(digest_size=16)
    h.update(np.asarray(x.shape, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(x).tobytes())
    h.update("\n".join(str(n) for n in names).encode())
    h.update(",".join(FEATURE_NAMES).encode())
    h.update(repr(cfg).encode())
    return h.hexdigest()


def features_cached(
    x: np.ndarray, names: np.ndarray, cache: Path, n_jobs: int, cfg: ClassicalConfig
) -> tuple[np.ndarray, np.ndarray]:
    identity = images_identity(x, names, cfg)
    if cache.exists():
        with np.load(cache) as z:
            if "identity" in z.files and str(z["identity"]) == identity:
                return z["features"], z["masks"]
        log.info("%s was built for different images; recomputing", cache)
    out = Parallel(n_jobs=n_jobs)(delayed(extract)(im, cfg) for im in x)
    feats = np.stack([f for f, _ in out])
    masks = np.stack([m for _, m in out]).astype(np.uint8)
    np.savez_compressed(cache, features=feats, masks=masks, identity=np.array(identity))
    return feats, masks


def segmentation_scores(pred: np.ndarray, true: np.ndarray, label: np.ndarray) -> dict[str, Any]:
    has_defect = true.reshape(len(true), -1).any(1)
    dice = np.array([dice_iou(p, t)[0] for p, t in zip(pred, true, strict=True)])
    iou = np.array([dice_iou(p, t)[1] for p, t in zip(pred, true, strict=True)])
    empty_pred = ~pred.reshape(len(pred), -1).any(1)
    return {
        "dice_mean_defect_images": float(dice[has_defect].mean()),
        "iou_mean_defect_images": float(iou[has_defect].mean()),
        "dice_by_label": {
            str(k): float(dice[(label == k) & has_defect].mean())
            for k in np.unique(label)
            if ((label == k) & has_defect).any()
        },
        "empty_prediction_rate_on_empty_masks": float(empty_pred[~has_defect].mean())
        if (~has_defect).any()
        else None,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--folds", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--preset", choices=sorted(PRESETS), default="nlm", help="denoising preset")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    arrays = load_arrays(args.data)
    folds = load_folds(args.folds, arrays)
    suffix = "" if args.preset == "nlm" else f"_{args.preset}"
    feats, pred_masks = features_cached(
        arrays.x,
        arrays.name,
        args.data.with_name(f"{args.data.stem}.features_classical{suffix}.npz"),
        args.n_jobs,
        PRESETS[args.preset],
    )
    y = arrays.y
    k = len(CLASS_NAMES)
    records = []
    for f in folds:
        x_eval = np.concatenate([feats[f.test], feats[f.novel]])
        val_p, eval_p, info = fit_predict(
            "lgbm",
            feats[f.train],
            y[f.train],
            feats[f.val],
            y[f.val],
            x_eval,
            k,
            args.seed,
            args.n_jobs,
        )
        test_p, novel_p = eval_p[: len(f.test)], eval_p[len(f.test) :]
        fold_dir = args.out / f"fold{f.fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            fold_dir / "logits.npz",
            val_logits=np.log(val_p + _EPS),
            val_y=y[f.val],
            val_index=f.val,
            test_logits=np.log(test_p + _EPS),
            test_y=y[f.test],
            test_index=f.test,
            novel_logits=np.log(novel_p + _EPS),
            novel_label=arrays.label[f.novel],
            novel_index=f.novel,
        )
        metrics = classification_report(y[f.test], test_p, CLASS_NAMES)
        metrics["novel_max_prob_mean"] = float(novel_p.max(1).mean())
        metrics["test_max_prob_mean"] = float(test_p.max(1).mean())
        metrics.update(info)
        (fold_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        records.append(metrics)
        log.info("fold %d: macro-F1 %.4f", f.fold, metrics["macro_f1"])

    def mean_std(key: str) -> dict[str, float]:
        v = np.array([r[key] for r in records], float)
        return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}

    summary: dict[str, Any] = {
        m: mean_std(m) for m in ("macro_f1", "balanced_accuracy", "accuracy", "ece", "nll")
    }
    summary["per_class_recall"] = {
        c: float(
            np.nanmean(
                [
                    np.nan if r["per_class_recall"][c] is None else r["per_class_recall"][c]
                    for r in records
                ]
            )
        )
        for c in CLASS_NAMES
    }
    summary["novel_vs_test_max_prob"] = {
        "novel": mean_std("novel_max_prob_mean")["mean"],
        "test": mean_std("test_max_prob_mean")["mean"],
    }
    if arrays.mask is not None:
        summary["segmentation"] = segmentation_scores(pred_masks, arrays.mask, arrays.label)
    (args.out / "results.json").write_text(
        json.dumps({"folds": records, "summary": summary}, indent=2)
    )

    lines = ["| metric | mean ± std over folds |", "|---|---|"]
    for m in ("macro_f1", "balanced_accuracy", "accuracy", "ece", "nll"):
        lines.append(f"| {m} | {summary[m]['mean']:.4f} ± {summary[m]['std']:.4f} |")
    lines += ["", "| class | recall |", "|---|---|"]
    lines += [f"| {c} | {v:.3f} |" for c, v in summary["per_class_recall"].items()]
    lines += [
        "",
        f"Mean max probability: closed-set test {summary['novel_vs_test_max_prob']['test']:.3f}, "
        f"novel (classes 2, 5) {summary['novel_vs_test_max_prob']['novel']:.3f}",
    ]
    if "segmentation" in summary:
        s = summary["segmentation"]
        lines += [
            "",
            "Threshold segmentation vs Carinthia-S masks: "
            f"Dice {s['dice_mean_defect_images']:.3f}, "
            f"IoU {s['iou_mean_defect_images']:.3f} (images with a defect); "
            f"empty prediction on empty masks {s['empty_prediction_rate_on_empty_masks']}",
        ]
    text = "\n".join(lines) + "\n"
    (args.out / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
