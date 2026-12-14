"""Audit historical S2 errors on development rows only. No model fitting or policy replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from audit_review_inputs import digest

from reliable_adc.data.wm811k import CLASSES
from reliable_adc.sem.near_duplicates import group_near_duplicates
from reliable_adc.splits import fingerprint, load_splits
from reliable_adc.uncertainty.calibration import softmax
from reliable_adc.uncertainty.lot_diagnostic import quantile_bins, randomise, reachable


def representatives(x, lots, height, width, dies, hashes):
    """Pick the first source row of each component, independently of labels and predictions."""
    _, exact = np.unique(np.column_stack([lots, hashes]), axis=0, return_index=True)
    _, ids, n = np.unique(
        np.column_stack([lots, height, width, dies]),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    ids = ids.reshape(-1)
    keep = []
    largest = 1
    overlap = []
    for idx in np.split(ids.argsort(kind="stable"), n.cumsum()[:-1]):
        if len(idx) == 1:
            keep.append(idx[0])
            continue
        fail = x[idx] == 2
        labels = group_near_duplicates(fail.astype(np.uint8) * 255, radius=12, hash_size=16)
        _, first, sizes = np.unique(labels, return_index=True, return_counts=True)
        keep.extend(idx[first])
        largest = max(largest, int(sizes.max()))
        duplicates = np.flatnonzero(first[labels] != np.arange(len(idx)))
        if len(duplicates):
            a, b = fail[duplicates], fail[first[labels[duplicates]]]
            union = (a | b).sum((1, 2))
            overlap.extend(
                np.divide((a & b).sum((1, 2)), union, out=np.ones(len(a)), where=union > 0)
            )
    return exact, np.asarray(keep), largest, overlap


def main(executor):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=199)
    args = ap.parse_args()
    root = args.root
    a = args.audit
    report = json.loads((a / "inventory.json").read_text())
    data = root / "data/processed/wm811k_pad64.npz"
    split_path = root / "data/splits/lot.npz"
    if digest(data) != report["data_sha256"] or digest(split_path) != report["splits"]["lot"]:
        raise ValueError("historical artifacts changed")
    with np.load(a / "protocol.npz") as index:
        sealed, hashes = index["sealed"], index["map_hash"]
    with np.load(data) as d:
        fp = fingerprint(d["source_index"])
        if (
            fp != report["fingerprint"]
            or report["heldout_sha256"]
            != hashlib.sha256(
                np.asarray(d["source_index"][sealed], dtype="<i8").tobytes()
            ).hexdigest()
        ):
            raise ValueError("protocol mismatch")
        x, y, lots, dies, h, w = (
            d[k] for k in ("x", "y", "lot", "die_count", "orig_height", "orig_width")
        )
    folds = load_splits(split_path, fp)
    pooled = {}
    per_fold = []
    overlaps = []
    largest = 0
    jobs = []
    for s in folds:
        name = f"lot_f{s.fold}_ce_s0"
        path = root / "runs/cnn" / name / "logits.npz"
        if digest(path) != report["runs"][name]["logit_sha256"]:
            raise ValueError(f"{name} changed")
        ok = ~sealed[s.test]
        idx = s.test[ok]
        with np.load(path) as z:
            p = softmax(z["test_logits"][ok])
        true = y[idx]
        pred = p.argmax(1)
        wrong = pred != true
        _, g, sizes = np.unique(lots[idx], return_inverse=True, return_counts=True)
        counts = np.bincount(g[wrong], minlength=len(sizes))
        share = np.bincount(g, weights=pred != CLASSES.index("none")) / sizes
        conf = quantile_bins(p.max(1), 10)
        layout = quantile_bins(dies[idx], 4)
        primary = np.column_stack([true, conf, layout])
        exact, near, m, ov = representatives(x[idx], g, h[idx], w[idx], dies[idx], hashes[idx])
        largest = max(m, largest)
        overlaps.extend(ov)
        novel = ~np.isin(hashes[idx], hashes[np.concatenate([s.train, s.val])])
        all_rows = np.arange(len(idx))
        cases = [
            ("primary", primary, all_rows),
            ("unconditional", np.zeros(len(idx)), all_rows),
            ("predicted", np.column_stack([pred, conf, layout]), all_rows),
            ("lot_share", np.column_stack([primary, quantile_bins(share, 5)[g]]), all_rows),
            ("layout", np.column_stack([primary, h[idx], w[idx], dies[idx]]), all_rows),
            ("drop_top", primary, g != counts.argmax()),
            ("exact", primary, np.sort(exact)),
            ("dhash", primary, np.sort(near)),
            ("novel", primary, novel),
        ]
        per_fold.append(
            dict(
                fold=s.fold,
                n=len(idx),
                lots=len(sizes),
                errors=int(counts.sum()),
                lots_with_multiple_errors=int((counts > 1).sum()),
                max_errors=int(counts.max()),
                reachable={
                    str(b): reachable(counts, len(idx), (b * len(idx) // 100) // 5)
                    for b in (1, 2, 5, 10, 15, 20)
                },
                tests={},
            )
        )
        for j, (key, groups, keep) in enumerate(cases):
            args_for_test = (
                wrong[keep],
                g[keep],
                groups[keep],
                args.repeats,
                20261214 + 100 * s.fold + j,
            )
            jobs.append((s.fold, key, executor.submit(randomise, *args_for_test)))
    for fold, key, job in jobs:
        info, draws = job.result()
        per_fold[fold]["tests"][key] = summarise(info, draws)
        if key not in pooled:
            pooled[key] = ({k: 0 for k in info}, np.zeros_like(draws))
        totals, null = pooled[key]
        for k, v in info.items():
            totals[k] += v
        null += draws
    tests = {}
    for key, (totals, null) in pooled.items():
        item = summarise(totals, null)
        item["positive_folds"] = sum(
            r["tests"][key]["pairs"] > r["tests"][key]["mean"] for r in per_fold
        )
        tests[key] = item
        print(key, item, flush=True)
    n = sum(r["n"] for r in per_fold)
    if n != report["rows"] - report["heldout_rows"]:
        raise ValueError("development count mismatch")
    ceiling = {
        k: sum(r["reachable"][k] for r in per_fold) * 10000 / n for k in per_fold[0]["reachable"]
    }
    print("reachable per 10k by review budget (%)", ceiling)
    result = dict(
        repeats=args.repeats,
        seed=20261214,
        heldout_sha256=report["heldout_sha256"],
        inventory_sha256=digest(a / "inventory.json"),
        folds=per_fold,
        pooled=tests,
        reachable_per_10k=ceiling,
        largest_dhash_component=largest,
        merged_count=len(overlaps),
        median_iou=float(np.median(overlaps)) if overlaps else None,
        low_iou_count=int(np.sum(np.asarray(overlaps) < 0.5)),
    )
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


def summarise(info, draws):
    mean = float(draws.mean())
    return dict(
        **info,
        mean=mean,
        ratio=info["pairs"] / mean if mean else None,
        p=(int((draws >= info["pairs"]).sum()) + 1) / (len(draws) + 1),
        movable_fraction=info["movable_errors"] / info["errors"] if info["errors"] else None,
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))) as pool:
        main(pool)
