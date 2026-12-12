"""Compare SEM training conditions with bootstrap confidence intervals (CPU).

Each condition is a set of runs (one per fold) given as ``NAME=GLOB``; the first is
the reference. For every condition, test predictions are pooled over folds and the
script reports macro-F1 and class-6 recall with 95% bootstrap intervals; with
``--data``, whole near-duplicate groups are resampled rather than single images. When a
condition has exactly the reference's test images (same folds, another model or
training choice), the difference to the reference is bootstrapped *paired*, over
the same resampled images, which is far tighter than comparing two intervals.

With ``--data`` (the main, grouped cache), each test image is also marked as
having a near-duplicate *twin* in its run's training images or not, and accuracy
is reported for both. Under a random split, twins appear in training, and the gap
shows how much a non-grouped split flatters a model.

Usage:
    python scripts/analyse_sem_ablation.py --data data/processed/carinthia_256.npz \
        --out runs/sem_ablation \
        main='runs/sem/dinov2_vits14_f*_weighted_ce_s0' \
        random_split='runs/sem_ablation_runs/random/dinov2_vits14_f*' \
        no_crop='runs/sem_ablation_runs/nocrop/dinov2_vits14_f*'
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any

import numpy as np

from reliable_adc.metrics import macro_f1
from reliable_adc.sem.data import CLASS_NAMES, load_arrays

K = len(CLASS_NAMES)
NO_DEFECT = CLASS_NAMES.index("class6")


def pooled(runs: list[Path]) -> dict[str, np.ndarray]:
    """Test labels, predictions and indices over folds, plus each image's train set id."""
    y, pred, idx, fold = [], [], [], []
    trains: list[np.ndarray] = []
    for k, run in enumerate(sorted(runs)):
        with np.load(run / "logits.npz") as z:
            y.append(z["test_y"])
            pred.append(z["test_logits"].argmax(1))
            idx.append(z["test_index"])
            fold.append(np.full(len(z["test_y"]), k))
        feats = run / "features.npz"
        if feats.exists():
            with np.load(feats) as z:
                trains.append(z["train_index"])
    out = {
        "y": np.concatenate(y),
        "pred": np.concatenate(pred),
        "index": np.concatenate(idx),
        "fold": np.concatenate(fold),
    }
    if len(trains) == len(runs):
        out["train_sets"] = np.array(trains, dtype=object)
    return out


def metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    c6 = y == NO_DEFECT
    return {
        "macro_f1": macro_f1(y, pred, K),
        "class6_recall": float((pred[c6] == NO_DEFECT).mean()) if c6.any() else float("nan"),
        "accuracy": float((pred == y).mean()),
    }


def bootstrap(
    y: np.ndarray,
    pred: np.ndarray,
    ref_pred: np.ndarray | None = None,
    n: int = 1000,
    seed: int = 0,
    groups: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    """Point estimate and 95% interval per metric; with ``ref_pred``, of the paired difference.

    With ``groups`` (one near-duplicate group id per image), whole groups are drawn
    with replacement, since re-imaged sites have correlated errors; paired
    comparisons use the same drawn groups for both predictions.
    """
    rng = np.random.default_rng(seed)
    members: list[np.ndarray] | None = None
    if groups is not None:
        _, inv = np.unique(groups, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        members = np.split(order, np.cumsum(np.bincount(inv))[:-1])
    point = metrics(y, pred)
    if ref_pred is not None:
        ref = metrics(y, ref_pred)
        point = {k: point[k] - ref[k] for k in point}
    draws: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(n):
        if members is None:
            i = rng.integers(0, len(y), len(y))
        else:
            i = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        m = metrics(y[i], pred[i])
        if ref_pred is not None:
            r = metrics(y[i], ref_pred[i])
            m = {k: m[k] - r[k] for k in m}
        for k, v in m.items():
            draws[k].append(v)
    return {
        k: {
            "value": point[k],
            "lo": float(np.nanpercentile(draws[k], 2.5)),
            "hi": float(np.nanpercentile(draws[k], 97.5)),
        }
        for k in point
    }


def twin_split(p: dict[str, np.ndarray], groups: np.ndarray) -> dict[str, Any] | None:
    """Accuracy on test images with and without a near-duplicate in their training set."""
    if "train_sets" not in p:
        return None
    sizes = np.bincount(groups)
    twin = np.zeros(len(p["y"]), bool)
    for k, train in enumerate(p["train_sets"]):
        in_train = np.zeros(len(sizes), bool)
        in_train[groups[np.asarray(train, dtype=np.int64)]] = True
        rows = p["fold"] == k
        g = groups[p["index"][rows]]
        twin[rows] = in_train[g] & (sizes[g] > 1)
    correct = p["pred"] == p["y"]
    return {
        "n_with_twin": int(twin.sum()),
        "share_with_twin": float(twin.mean()),
        "accuracy_with_twin": float(correct[twin].mean()) if twin.any() else float("nan"),
        "accuracy_without_twin": float(correct[~twin].mean()) if (~twin).any() else float("nan"),
    }


def _ci(m: dict[str, float], signed: bool = False) -> str:
    f = "+.3f" if signed else ".3f"
    return f"{m['value']:{f}} [{m['lo']:{f}}, {m['hi']:{f}}]"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("conditions", nargs="+", help="NAME=GLOB of run folders; first = reference")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=None, help="grouped cache, for the twin split")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args(argv)

    groups = load_arrays(args.data).group if args.data else None
    conds: dict[str, dict[str, np.ndarray]] = {}
    for spec in args.conditions:
        name, _, pattern = spec.partition("=")
        runs = [Path(p) for p in glob.glob(pattern) if (Path(p) / "logits.npz").exists()]
        if not runs:
            raise SystemExit(f"{name}: no finished runs match {pattern}")
        conds[name] = pooled(runs)
    ref_name = next(iter(conds))
    ref = conds[ref_name]
    order = np.lexsort((ref["index"],))
    results: dict[str, Any] = {}
    for name, p in conds.items():
        res: dict[str, Any] = {
            "n_test": len(p["y"]),
            "ci": bootstrap(
                p["y"],
                p["pred"],
                n=args.n_boot,
                groups=None if groups is None else groups[p["index"]],
            ),
        }
        if name != ref_name and np.array_equal(np.sort(p["index"]), ref["index"][order]):
            o = np.argsort(p["index"])
            res["paired_diff_vs_ref"] = bootstrap(
                p["y"][o],
                p["pred"][o],
                ref["pred"][order],
                n=args.n_boot,
                groups=None if groups is None else groups[p["index"][o]],
            )
        if groups is not None:
            res["twins"] = twin_split(p, groups)
        results[name] = res

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ablation.json").write_text(json.dumps(results, indent=2))
    lines = [
        f"Reference: {ref_name}. 95% bootstrap intervals over pooled test "
        + ("near-duplicate groups." if groups is not None else "images."),
        "",
        "| condition | n test | macro-F1 | class-6 recall | Δ macro-F1 vs ref (paired) "
        "| share with twin in train | acc. with twin | acc. without |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        diff = _ci(r["paired_diff_vs_ref"]["macro_f1"], True) if "paired_diff_vs_ref" in r else "–"
        t = r.get("twins") or {}
        tw = [
            f"{t[k]:.3f}" if k in t and t[k] == t[k] else "–"
            for k in ("share_with_twin", "accuracy_with_twin", "accuracy_without_twin")
        ]
        f1, c6 = _ci(r["ci"]["macro_f1"]), _ci(r["ci"]["class6_recall"])
        lines.append(f"| {name} | {r['n_test']} | {f1} | {c6} | {diff} | " + " | ".join(tw) + " |")
    text = "\n".join(lines) + "\n"
    (args.out / "ablation.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
