"""Compare review budgets and historical transfer errors outside the holdout."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from audit_review_inputs import digest
from scipy.special import xlogy

from reliable_adc.data.wm811k import CLASSES
from reliable_adc.uncertainty.calibration import softmax

NONE = CLASSES.index("none")


def orders(p):
    """Lowest score reviewed first. Break ties by source order without labels."""
    top = np.sort(p, axis=1)[:, -2:]
    return {
        "confidence": np.argsort(top[:, 1], kind="stable"),
        "margin": np.argsort(top[:, 1] - top[:, 0], kind="stable"),
        "entropy": np.argsort(xlogy(p, p).sum(1), kind="stable"),
    }


def score(y, p, auto):
    pred = p.argmax(1)
    error = auto & (pred != y)
    k = len(CLASSES)
    matrix = np.zeros((k, k), dtype=int)
    np.add.at(matrix, (y[auto], pred[auto]), 1)
    return dict(
        n=len(y),
        auto=int(auto.sum()),
        errors=int(error.sum()),
        errors_per_10k=float(error.mean() * 10000),
        missed_pattern=int((error & (pred == NONE)).sum()),
        spurious_pattern=int((error & (y == NONE)).sum()),
        high_conf_errors=int((error & (p.max(1) >= 0.99)).sum()),
        class_counts=np.bincount(y, minlength=k).tolist(),
        auto_confusion=matrix.tolist(),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    root = args.root
    inventory = args.audit / "inventory.json"
    report = json.loads(inventory.read_text())
    data = root / "data/processed/wm811k_pad64.npz"
    if digest(data) != report["data_sha256"]:
        raise ValueError("input changed")
    with np.load(args.audit / "protocol.npz") as protocol, np.load(data) as d:
        sealed = protocol["sealed"]
        ids = np.asarray(d["source_index"][sealed], dtype="<i8")
        if hashlib.sha256(ids.tobytes()).hexdigest() != report["heldout_sha256"]:
            raise ValueError("holdout changed")
    results = {}
    for name, record in report["runs"].items():
        path = root / "runs/cnn" / name / "logits.npz"
        if digest(path) != record["logit_sha256"]:
            raise ValueError(f"{name} changed")
        with np.load(path) as z:
            keep = ~sealed[z["test_index"]]
            y, logits = z["test_y"][keep], z["test_logits"][keep]
            src = ~sealed[z["val_index"]]
            sy, sl = z["val_y"][src], z["val_logits"][src]
        p = softmax(logits)
        rows = {"all": score(y, p, np.ones(len(y), dtype=bool))}
        for criterion, order in orders(p).items():
            for budget in (5, 10):
                auto = np.ones(len(y), dtype=bool)
                auto[order[: len(y) * budget // 100]] = False
                rows[f"{criterion}_{budget}"] = score(y, p, auto)
        if "legacy_empirical" in record:
            archive = root / "runs/uncertainty" / f"{name}.json"
            legacy = json.loads(archive.read_text())
            (rule,) = [
                r["test"]
                for r in legacy["selective"]
                if r["delta"] is None and r["target_risk"] == 0.01
            ]
            if rule["n_accepted"] != record["legacy_empirical"]["accepted"]:
                raise ValueError("legacy threshold record changed")
            temperature = legacy["flat"]["temperature"]
            threshold = rule["threshold"]
            for part, labels, scores in [("source_val", sy, sl), ("target", y, logits)]:
                probs = softmax(scores, temperature)
                rows[part] = score(labels, probs, probs.max(1) >= threshold)
            rows.update(
                temperature=temperature, threshold=threshold, archive_sha256=digest(archive)
            )
        results[name] = rows
    summary = {}
    for key in results["lot_f0_ce_s0"]:
        items = [r[key] for name, r in results.items() if name.startswith("lot_")]
        totals = {k: sum(i[k] for i in items) for k in ("n", "auto", "errors", "missed_pattern")}
        totals["errors_per_10k"] = 10000 * totals["errors"] / totals["n"]
        summary[key] = totals
        print(key, totals)
    for name, rows in results.items():
        if "target" in rows:
            for key in ("source_val", "target"):
                r = rows[key]
                print(name, key, r["n"], r["auto"], r["errors"], r["missed_pattern"])
    result = dict(inventory_sha256=digest(inventory), classes=CLASSES, s2=summary, runs=results)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
