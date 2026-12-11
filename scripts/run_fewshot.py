"""Few-shot curves of frozen embeddings on every Carinthia fold (CPU).

Usage:
    python scripts/run_fewshot.py --data data/processed/carinthia_256.npz \
        --folds data/processed/carinthia_folds.npz \
        --features runs/sem/features/dinov2_vits14.npz runs/sem/features/resnet50.npz \
        --out runs/sem/fewshot
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from reliable_adc.sem.data import CLASS_NAMES, load_arrays, load_folds
from reliable_adc.sem.fewshot import PROBES, fewshot_curve

log = logging.getLogger("run_fewshot")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--folds", type=Path, required=True)
    ap.add_argument("--features", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 2, 5, 10, 20, 50])
    ap.add_argument("--repeats", type=int, default=20)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    arrays = load_arrays(args.data)
    folds = load_folds(args.folds, arrays)
    y = arrays.y
    shots_list: list[int | None] = [*args.shots, None]
    results: dict[str, Any] = {}
    for path in args.features:
        with np.load(path) as z:
            if not np.array_equal(z["name"], arrays.name):
                raise ValueError(f"{path} rows do not match {args.data}")
            feats = z["features"]
        per_fold = [
            fewshot_curve(
                feats, y, f.train, f.test, shots_list, args.repeats, len(CLASS_NAMES), seed=f.fold
            )
            for f in folds
        ]
        summary: dict[str, dict[str, dict[str, float]]] = {}
        for p in PROBES:
            summary[p] = {}
            for key in per_fold[0][p]:
                means = np.array([pf[p][key]["mean"] for pf in per_fold])
                summary[p][key] = {
                    "mean": float(means.mean()),
                    "std_over_folds": float(means.std(ddof=1)) if len(means) > 1 else 0.0,
                }
        results[path.stem] = {"per_fold": per_fold, "summary": summary}
        log.info("%s: %s", path.stem, summary)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=2))
    keys = [str(s) for s in args.shots] + ["all"]
    lines = [
        "| features | probe | "
        + " | ".join(f"{k} shots" if k != "all" else "all" for k in keys)
        + " |"
    ]
    lines.append("|---" * (len(keys) + 2) + "|")
    for name, r in results.items():
        for p in PROBES:
            cells = " | ".join(
                f"{r['summary'][p][k]['mean']:.3f} ± {r['summary'][p][k]['std_over_folds']:.3f}"
                for k in keys
            )
            lines.append(f"| {name} | {p} | {cells} |")
    text = (
        "Test macro-F1 (mean ± std over folds; each fold averages the repeats)\n\n"
        + "\n".join(lines)
        + "\n"
    )
    (args.out / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
