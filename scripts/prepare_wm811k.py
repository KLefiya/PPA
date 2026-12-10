"""Convert LSWMD.pkl into cached arrays and write a data report.

Usage:
    python scripts/prepare_wm811k.py --raw data/raw/LSWMD.pkl --out data/processed

Outputs (all under --out):
    wm811k_canonical.npz        every wafer, original sizes, pandas-free
    wm811k_<strategy><size>.npz labelled wafers, deduplicated, resized
    data_report.json            counts vs. published numbers, dedup and lot audit
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from reliable_adc.data.preprocess import STRATEGIES
from reliable_adc.data.processed import build_arrays
from reliable_adc.data.wm811k import (
    WaferTable,
    check_against_published,
    from_dataframe,
    load_canonical,
    read_lswmd,
    save_canonical,
)

log = logging.getLogger("prepare_wm811k")


def lot_audit(table: WaferTable) -> dict[str, object]:
    """How lots relate to the official split and how big they are."""
    labelled = table.labelled
    train_lots = set(table.lot[labelled & (table.official_split == "train")].tolist())
    test_lots = set(table.lot[labelled & (table.official_split == "test")].tolist())
    _, per_lot = np.unique(table.lot[labelled], return_counts=True)
    return {
        "labelled_lots": len(set(table.lot[labelled].tolist())),
        "official_train_lots": len(train_lots),
        "official_test_lots": len(test_lots),
        "lots_in_both_official_splits": len(train_lots & test_lots),
        "labelled_wafers_per_lot": {
            "min": int(per_lot.min()) if len(per_lot) else 0,
            "median": float(np.median(per_lot)) if len(per_lot) else 0.0,
            "max": int(per_lot.max()) if len(per_lot) else 0,
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--raw", type=Path, help="path to LSWMD.pkl")
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=STRATEGIES)
    parser.add_argument("--no-dedup", action="store_true", help="skip the duplicate policy")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    canonical = args.out / "wm811k_canonical.npz"
    if canonical.exists():
        log.info("loading cached %s", canonical)
        table = load_canonical(canonical)
    else:
        if args.raw is None:
            parser.error("--raw is required on the first run")
        log.info("reading %s", args.raw)
        table = from_dataframe(read_lswmd(args.raw))
        save_canonical(table, canonical)
        log.info("wrote %s", canonical)

    summary = table.summary()
    problems = check_against_published(summary)
    for p in problems:
        log.warning("count mismatch: %s", p)

    report: dict[str, object] = {
        "summary": summary,
        "published_count_mismatches": problems,
        "lots": lot_audit(table),
        "outputs": {},
    }
    for strategy in args.strategies:
        arrays, dedup = build_arrays(table, args.size, strategy, dedup=not args.no_dedup)
        out = args.out / f"wm811k_{strategy}{args.size}.npz"
        arrays.save(out, strategy=strategy, size=args.size, dedup=not args.no_dedup)
        log.info("wrote %s (%d wafers)", out, len(arrays))
        report["outputs"][strategy] = {"path": str(out), "wafers": len(arrays)}  # type: ignore[index]
        if dedup is not None:
            report["dedup"] = dedup.to_dict()

    (args.out / "data_report.json").write_text(json.dumps(report, indent=2))
    log.info("wrote %s", args.out / "data_report.json")


if __name__ == "__main__":
    main()
