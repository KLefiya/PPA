"""Train a feature-based baseline on every fold of the chosen split schemes.

Usage:
    # Wu et al. features + LightGBM on S1/S2/S3
    python scripts/run_classical.py --data data/processed/wm811k_pad64.npz \
        --splits data/splits --out runs/classical/lgbm_pattern

    # shortcut audit: wafer-level features only, no defect pattern
    python scripts/run_classical.py --data data/processed/wm811k_pad64.npz \
        --splits data/splits --features shortcut --out runs/classical/lgbm_shortcut

Writes, under --out: test predictions per fold (``preds/<scheme>_fold<k>.npz``),
``results.json`` (all metrics, lot-bootstrap CI for macro-F1) and ``summary.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np

from reliable_adc.baselines.classical import fit_predict
from reliable_adc.data.processed import WaferArrays
from reliable_adc.data.wm811k import CLASSES
from reliable_adc.features import ALL_GROUPS, PATTERN_GROUPS, extract_features, feature_names
from reliable_adc.metrics import classification_report, lot_bootstrap_ci, macro_f1
from reliable_adc.reporting import aggregate, markdown_table
from reliable_adc.splits import SCHEMES, fingerprint, load_splits

log = logging.getLogger("run_classical")


def arrays_identity(arrays: WaferArrays) -> str:
    """Hash of the rows and the resized maps, so a cache never outlives its data."""
    h = hashlib.blake2b(digest_size=16)
    h.update(np.ascontiguousarray(arrays.source_index, dtype=np.int64).tobytes())
    h.update(np.asarray(arrays.x.shape, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(arrays.x).tobytes())
    return h.hexdigest()


def load_or_extract(
    arrays: WaferArrays, data_path: Path, groups: list[str], n_jobs: int
) -> tuple[np.ndarray, list[str]]:
    """Return features and column names, in the order of ``groups``.

    Each group is cached next to the arrays file together with the identity of the
    data it was computed from; a cache built for different data is recomputed.
    """
    identity = arrays_identity(arrays)
    blocks, names = [], []
    for g in groups:
        cache = data_path.with_name(f"{data_path.stem}.features_{g}.npz")
        block = None
        if cache.exists():
            with np.load(cache, allow_pickle=False) as z:
                if str(z["identity"]) == identity:
                    block = z["features"]
                else:
                    log.warning("%s was built for different data; recomputing", cache)
        if block is None:
            t0 = time.time()
            block = extract_features(arrays, [g], n_jobs=n_jobs)
            np.savez(cache, features=block, identity=np.asarray(identity))
            log.info("extracted %s features in %.0fs -> %s", g, time.time() - t0, cache)
        blocks.append(block)
        names += feature_names([g])
    return np.hstack(blocks), names


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True, help="directory of <scheme>.npz")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=SCHEMES)
    parser.add_argument("--features", nargs="+", default=list(PATTERN_GROUPS), choices=ALL_GROUPS)
    parser.add_argument("--model", default="lgbm", choices=["lgbm", "logreg"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    arrays = WaferArrays.load(args.data)
    x, names = load_or_extract(arrays, args.data, args.features, args.n_jobs)
    log.info("feature matrix %s (%s)", x.shape, ", ".join(args.features))
    fp = fingerprint(arrays.source_index)
    k = len(CLASSES)

    records = []
    (args.out / "preds").mkdir(parents=True, exist_ok=True)
    for scheme in args.schemes:
        for split in load_splits(args.splits / f"{scheme}.npz", fp):
            t0 = time.time()
            _, proba, info = fit_predict(
                args.model,
                x[split.train],
                arrays.y[split.train],
                x[split.val],
                arrays.y[split.val],
                x[split.test],
                n_classes=k,
                seed=args.seed,
                n_jobs=args.n_jobs,
            )
            y_test = arrays.y[split.test]
            report = classification_report(y_test, proba, CLASSES)
            pred = proba.argmax(axis=1)
            point, lo, hi = lot_bootstrap_ci(
                lambda idx, y=y_test, p=pred: macro_f1(y[idx], p[idx], k),
                arrays.lot[split.test],
                n_boot=args.n_boot,
                seed=args.seed,
            )
            report["macro_f1_ci95"] = [lo, hi]
            np.savez_compressed(
                args.out / "preds" / f"{scheme}_fold{split.fold}.npz",
                proba=proba.astype(np.float32),
                y=y_test,
                index=split.test,
            )
            records.append({"scheme": scheme, "fold": split.fold, "fit": info, "metrics": report})
            log.info(
                "%s fold %d: macro-F1 %.4f [%.4f, %.4f] (%.0fs)",
                scheme,
                split.fold,
                point,
                lo,
                hi,
                time.time() - t0,
            )

    summary = aggregate(records)
    results = {
        "args": {k_: str(v) for k_, v in vars(args).items()},
        "features": names,
        "data_fingerprint": fp,
        "summary": summary,
        "folds": records,
    }
    (args.out / "results.json").write_text(json.dumps(results, indent=2))
    table = markdown_table(summary)
    (args.out / "summary.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
