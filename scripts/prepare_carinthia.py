"""Build the Carinthia cache, near-duplicate groups, folds and a data report.

Usage:
    python scripts/prepare_carinthia.py --data data/raw/carinthia_s/data \
        --out data/processed --size 256

Ablations (to measure what the safeguards are worth; never for the main results):
``--crop 0`` keeps the border strip that leaks class 6, and ``--split random``
ignores the near-duplicate groups when building folds. Write those to another
``--out`` folder.

Writes ``carinthia_<size>.npz`` (cropped, resized images; masks if Carinthia-S;
labels; file names; near-duplicate groups), ``carinthia_folds.npz`` and
``carinthia_report.json`` (class counts, mask statistics, near-duplicate groups and
the border-shortcut audit).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from reliable_adc.sem import carinthia
from reliable_adc.sem.near_duplicates import dhash, groups_from_bits
from reliable_adc.sem.splits import NOVEL_LABELS, check_disjoint, fingerprint, make_folds

log = logging.getLogger("prepare_carinthia")


def _load(
    rec: carinthia.Record, size: int, crop: int = carinthia.CROP
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    raw = carinthia.load_image(rec.image_path, crop=0)
    image = carinthia.crop_border(raw, crop)
    # near-duplicates are always found on the standard crop, so an ablation that
    # changes the crop keeps the same groups and the same folds
    for_hash = carinthia.crop_border(raw)
    resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    feats_raw = carinthia.border_features(raw)
    feats_cropped = carinthia.border_features(image)
    mask = None
    if rec.mask_path is not None:
        m = carinthia.load_mask(rec.mask_path, crop)
        mask = cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST)
    return resized, np.stack([feats_raw, feats_cropped]), for_hash, mask


def border_audit(features: np.ndarray, labels: np.ndarray, seed: int = 0) -> dict[str, float]:
    """Cross-validated AUC of 'class 6 vs rest' from edge-strip statistics alone."""
    y = (labels == carinthia.NO_DEFECT_LABEL).astype(int)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    out = {}
    for k, name in enumerate(("raw", "cropped")):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        p = cross_val_predict(model, features[:, k], y, cv=cv, method="predict_proba")[:, 1]
        out[f"auc_class6_vs_rest_{name}"] = float(roc_auc_score(y, p))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="folder holding the csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--dup-radius", type=int, default=8)
    ap.add_argument("--hash-size", type=int, default=16)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--crop", type=int, default=carinthia.CROP, help="0 = ablation only")
    ap.add_argument(
        "--split",
        choices=("grouped", "random"),
        default="grouped",
        help="random = ignore near-duplicate groups (ablation only)",
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    records = carinthia.read_index(args.data)
    log.info("%d records from %s", len(records), args.data)
    loaded = Parallel(n_jobs=args.n_jobs)(delayed(_load)(r, args.size, args.crop) for r in records)
    x = np.stack([t[0] for t in loaded])
    border = np.stack([t[1] for t in loaded])
    labels = np.array([r.label for r in records])
    names = [r.name for r in records]
    has_masks = all(t[3] is not None for t in loaded)
    bits = np.stack([dhash(t[2], args.hash_size) for t in loaded])
    groups = groups_from_bits(bits, args.dup_radius)
    if np.bincount(groups).max() > max(5, 0.01 * len(groups)):
        log.warning(
            "largest near-duplicate group holds %d images: the hash is probably merging "
            "unrelated images; lower --dup-radius",
            np.bincount(groups).max(),
        )

    args.out.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {
        "x": x,
        "label": labels,
        "name": np.array(names),
        "group": groups,
        "dhash": bits,  # for scripts/dup_radius_sweep.py
    }
    report: dict[str, Any] = {
        "n_images": len(records),
        "size": args.size,
        "crop_px": args.crop,
        "split": args.split,
        "class_counts": {str(k): int((labels == k).sum()) for k in carinthia.LABELS},
        "fingerprint": fingerprint(names),
    }
    if has_masks:
        masks = np.stack([t[3] for t in loaded])  # type: ignore[misc]
        arrays["mask"] = masks
        frac = masks.reshape(len(masks), -1).mean(1)
        report["mask_foreground_median_by_class"] = {
            str(k): float(np.median(frac[labels == k])) for k in carinthia.LABELS
        }
        report["empty_masks_by_class"] = {
            str(k): int((frac[labels == k] == 0).sum()) for k in carinthia.LABELS
        }
    np.savez_compressed(args.out / f"carinthia_{args.size}.npz", **arrays)

    sizes = np.bincount(groups)
    multi = np.flatnonzero(sizes > 1)
    mixed = [int(g) for g in multi if len(set(labels[groups == g].tolist())) > 1]
    novel_mask = np.isin(labels, NOVEL_LABELS)
    report["near_duplicates"] = {
        "radius_bits": args.dup_radius,
        "hash_bits": args.hash_size**2,
        "groups_with_more_than_one_image": len(multi),
        "images_in_such_groups": int(sizes[multi].sum()),
        "largest_group": int(sizes.max()),
        "groups_with_mixed_labels": len(mixed),
        "novel_images_sharing_group_with_closed": int(
            sum(1 for i in np.flatnonzero(novel_mask) if (groups[~novel_mask] == groups[i]).any())
        ),
    }
    report["border_audit"] = border_audit(border, labels, args.seed)

    # random: every image its own group, so near-duplicates can straddle train and test
    split_groups = groups if args.split == "grouped" else np.arange(len(groups))
    folds = make_folds(labels, split_groups, n_folds=args.n_folds, seed=args.seed)
    fold_arrays: dict[str, Any] = {"fingerprint": np.array(report["fingerprint"])}
    report["folds"] = []
    for f in folds:
        check_disjoint(f, split_groups)
        for part in ("train", "val", "test", "novel"):
            fold_arrays[f"f{f.fold}_{part}"] = getattr(f, part)
        report["folds"].append(
            {
                part: {str(k): int((labels[getattr(f, part)] == k).sum()) for k in carinthia.LABELS}
                for part in ("train", "val", "test")
            }
        )
    np.savez(args.out / "carinthia_folds.npz", **fold_arrays)
    (args.out / "carinthia_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "folds"}, indent=2))


if __name__ == "__main__":
    main()
