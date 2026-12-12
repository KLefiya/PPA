"""Leave-one-class-out novelty test on frozen embeddings, every fold (CPU).

Each closed class is held out in turn. A logistic-regression probe is trained on
the other three, and every image of the held-out class is scored as novel. Reports
detection AUROC (MSP, energy, Mahalanobis, kNN) and, at a 1% risk target, how many
novel images leak into the auto route with and without a feature-space gate.

Usage:
    python scripts/run_sem_loco.py --data data/processed/carinthia_256.npz \
        --folds data/processed/carinthia_folds.npz \
        --features runs/sem/features/dinov2_vits14.npz runs/sem/features/resnet50.npz \
        --out runs/sem/loco
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from reliable_adc.sem.data import CLASS_NAMES, load_arrays, load_folds
from reliable_adc.sem.novelty import leave_one_class_out

log = logging.getLogger("run_sem_loco")

COLUMNS = (
    ("n novel", "n_novel", ".0f"),
    ("AUROC MSP", "auroc_msp", ".3f"),
    ("AUROC energy", "auroc_energy", ".3f"),
    ("AUROC Mahalanobis", "auroc_mahalanobis", ".3f"),
    ("AUROC kNN", "auroc_knn", ".3f"),
    ("conf only: auto", "conf_auto_share", ".3f"),
    ("risk", "conf_risk", ".3f"),
    ("novel auto", "conf_novel_auto", ".3f"),
    ("kNN gate: auto", "knn0.95_auto_share", ".3f"),
    ("risk", "knn0.95_risk", ".3f"),
    ("novel auto", "knn0.95_novel_auto", ".3f"),
)


def summarise(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for key in rows[0]:
        v = np.array([r[key] for r in rows], dtype=np.float64)
        v = v[~np.isnan(v)]
        if len(v):
            out[key] = {
                "mean": float(v.mean()),
                "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                "n": len(v),
            }
    return out


def markdown(summary: dict[str, dict[str, dict[str, dict[str, float]]]]) -> str:
    head = "| features | held-out class | " + " | ".join(c[0] for c in COLUMNS) + " |"
    lines = [head, "|---" * (len(COLUMNS) + 2) + "|"]
    for arch, per_class in summary.items():
        for cls, s in per_class.items():
            cells = []
            for _, key, fmt in COLUMNS:
                if key not in s:
                    cells.append("–")
                elif fmt == ".0f" or s[key]["n"] < 2:
                    cells.append(f"{s[key]['mean']:{fmt}}")
                else:
                    cells.append(f"{s[key]['mean']:{fmt}} ± {s[key]['std']:{fmt}}")
            lines.append(f"| {arch} | {cls} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--folds", type=Path, required=True)
    ap.add_argument("--features", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--target", type=float, default=0.01)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    arrays = load_arrays(args.data)
    folds = load_folds(args.folds, arrays)
    y = arrays.y
    per_run: list[dict[str, Any]] = []
    summary: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for path in args.features:
        with np.load(path) as z:
            if not np.array_equal(z["name"], arrays.name):
                raise ValueError(f"{path} rows do not match {args.data}")
            feats = z["features"]
        by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for f in folds:
            for c, cname in enumerate(CLASS_NAMES):
                res = leave_one_class_out(
                    feats, y, f.train, f.val, f.test, c, args.target, seed=f.fold
                )
                res.update(features=path.stem, fold=f.fold)
                per_run.append(res)
                by_class[cname].append({k: v for k, v in res.items() if k != "features"})
                log.info(
                    "%s fold %d held-out %s: AUROC knn %.3f, novel auto %.3f -> %.3f",
                    path.stem,
                    f.fold,
                    cname,
                    res["auroc_knn"],
                    res["conf_novel_auto"],
                    res["knn0.95_novel_auto"],
                )
        summary[path.stem] = {c: summarise(rows) for c, rows in by_class.items()}

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(
        json.dumps({"runs": per_run, "summary": summary}, indent=2)
    )
    text = markdown(summary)
    (args.out / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
