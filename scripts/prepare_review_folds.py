"""Build S2 development folds after removing all sealed rows and linking duplicate lots."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from audit_review_inputs import digest, holdout

from reliable_adc.data.processed import WaferArrays
from reliable_adc.data.wm811k import CLASSES
from reliable_adc.splits import fingerprint, lot_splits, reserve_calibration, save_splits


def row_hash(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.audit / "inventory.json").read_text())
    if digest(args.data) != report["data_sha256"]:
        raise ValueError("data changed since the audit")
    original = WaferArrays.load(args.data)
    with np.load(args.audit / "protocol.npz") as z:
        maps = z["map_hash"]
        sealed, components = holdout(original.lot, maps, report["seed"])
        if not np.array_equal(sealed, z["sealed"]) or not np.array_equal(
            components, z["components"]
        ):
            raise ValueError("inconsistent holdout or linked lots")
    if row_hash(original.source_index[sealed]) != report["heldout_sha256"]:
        raise ValueError("reserved source rows changed")
    dev = original.subset(np.flatnonzero(~sealed))
    if np.intersect1d(maps[sealed], maps[~sealed]).size:
        raise ValueError("map leakage")
    groups = components[~sealed]
    fp = fingerprint(dev.source_index)
    splits = lot_splits(dev.y, groups, seed=0)
    tests = np.concatenate([s.test for s in splits])
    if not np.array_equal(np.sort(tests), np.arange(len(dev))):
        raise ValueError("incomplete test partition")
    folds = []
    for s in splits:
        val, cal = reserve_calibration(s, dev.lot, components=groups)
        parts = dict(train=s.train, val=val, cal=cal, test=s.test)
        if not np.array_equal(np.sort(np.concatenate(list(parts.values()))), np.arange(len(dev))):
            raise ValueError("incomplete development partition")
        counts = {}
        for key, idx in parts.items():
            classes = np.bincount(dev.y[idx], minlength=len(CLASSES))
            counts[key] = dict(
                n=len(idx),
                lots=len(np.unique(dev.lot[idx])),
                components=len(np.unique(groups[idx])),
                classes=classes.tolist(),
                index_sha256=row_hash(idx),
            )
            print(s.fold, key, len(idx), classes.tolist(), flush=True)
        folds.append(counts)
    if any(0 in part["classes"] for fold in folds for part in fold.values()):
        raise ValueError("missing class in at least one partition")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    dev.save(out / "wm811k_pad64.npz")
    np.savez_compressed(out / "components.npz", fingerprint=fp, components=groups)
    save_splits(splits, out / "lot.npz", fp)
    manifest = dict(
        classes=CLASSES,
        fingerprint=fp,
        heldout_sha256=report["heldout_sha256"],
        inventory_sha256=digest(args.audit / "inventory.json"),
        files={p.name: digest(p) for p in sorted(out.glob("*.npz"))},
        folds=folds,
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
