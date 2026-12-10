"""Build S1 (random), S2 (lot) and S3 (official) splits for a processed arrays file.

Usage:
    python scripts/make_splits.py --data data/processed/wm811k_pad64.npz --out data/splits

The splits depend only on which wafers are in the file, not on the resize strategy,
so one set serves both ``stretch`` and ``pad`` arrays built from the same data.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from reliable_adc.data.processed import WaferArrays
from reliable_adc.data.wm811k import CLASSES
from reliable_adc.splits import (
    SCHEMES,
    check_split,
    fingerprint,
    make_splits,
    save_splits,
    summarise,
)

log = logging.getLogger("make_splits")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/splits"))
    parser.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=SCHEMES)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    arrays = WaferArrays.load(args.data)
    fp = fingerprint(arrays.source_index)
    report: dict[str, object] = {"data": str(args.data), "fingerprint": fp, "schemes": {}}
    for scheme in args.schemes:
        splits = make_splits(
            scheme,
            arrays.y,
            arrays.lot,
            arrays.official_split,
            n_folds=args.folds,
            val_frac=args.val_frac,
            seed=args.seed,
        )
        lot_check = None if scheme == "random" else arrays.lot
        for s in splits:
            check_split(s, len(arrays), lot_check)
        shared_lots = [
            int(np.intersect1d(arrays.lot[s.train], arrays.lot[s.test]).size) for s in splits
        ]
        out = args.out / f"{scheme}.npz"
        save_splits(splits, out, fp)
        log.info("wrote %s (%d folds)", out, len(splits))
        report["schemes"][scheme] = {  # type: ignore[index]
            "path": str(out),
            "lots_shared_by_train_and_test": shared_lots,
            "parts": summarise(splits, arrays.y, len(CLASSES)),
        }
    report["classes"] = list(CLASSES)
    (args.out / "splits_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
