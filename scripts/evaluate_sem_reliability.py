"""Reliability layer over every finished SEM run (classical folds and deep runs).

Usage:
    python scripts/evaluate_sem_reliability.py runs/sem --out runs/sem_reliability

Finds every directory under the given roots that holds ``logits.npz``. Runs are
grouped into models by name (``<arch>_f<fold>_<tag>_s<seed>``, or ``<model>/fold<k>``
for the classical baseline); seeds of the same model and fold are also combined into
a deep ensemble (mean softmax). Writes ``results.json`` (every metric per run and
per model) and ``summary.md`` (mean ± std over folds).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from reliable_adc.sem.reliability import ALPHAS, TARGETS, evaluate_run
from reliable_adc.uncertainty.ensemble import mean_proba_logits

log = logging.getLogger("evaluate_sem_reliability")
_DEEP = re.compile(r"^(?P<arch>.+)_f(?P<fold>\d+)_(?P<tag>.+)_s(?P<seed>\d+)$")
_FOLD = re.compile(r"^fold(?P<fold>\d+)$")


def parse_run(run: Path) -> tuple[str, int, int] | None:
    """``(model, fold, seed)`` from a run directory's name."""
    if m := _FOLD.match(run.name):
        return run.parent.name, int(m["fold"]), 0
    if m := _DEEP.match(run.name):
        return f"{m['arch']}_{m['tag']}", int(m["fold"]), int(m["seed"])
    return None


def _load(path: Path) -> dict[str, np.ndarray] | None:
    if not path.exists():
        return None
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def ensemble_outputs(
    members: list[Path],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    """Mean-softmax logits of several seeds; shift logits only if every member has them."""
    logs = [_load(m / "logits.npz") for m in members]
    assert all(lg is not None for lg in logs)
    first = logs[0]
    assert first is not None
    for lg in logs[1:]:
        assert lg is not None
        if not np.array_equal(lg["test_index"], first["test_index"]):
            raise ValueError(f"members of {members[0].name} were evaluated on different images")
    combined = dict(first)
    for key in ("val_logits", "test_logits", "novel_logits"):
        if key in first:
            combined[key] = mean_proba_logits([lg[key] for lg in logs if lg is not None])
    shifts = [_load(m / "shift_logits.npz") for m in members]
    shift = None
    if all(s is not None for s in shifts):
        s0 = shifts[0]
        assert s0 is not None
        shift = {"test_y": s0["test_y"]}
        for key in s0:
            if key != "test_y":
                shift[key] = mean_proba_logits([s[key] for s in shifts if s is not None])
    return combined, shift


def mean_std(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    keys = sorted({k for r in rows for k, v in r.items() if isinstance(v, (int, float))})
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows if k in r], dtype=float)
        v = v[~np.isnan(v)]
        if len(v):
            out[k] = {
                "mean": float(v.mean()),
                "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                "n": len(v),
            }
    return out


def _cell(s: dict[str, dict[str, float]], key: str, fmt: str = ".3f") -> str:
    if key not in s:
        return "–"
    v = s[key]
    return f"{v['mean']:{fmt}} ± {v['std']:{fmt}}" if v["n"] > 1 else f"{v['mean']:{fmt}}"


def summary_markdown(models: dict[str, dict[str, dict[str, float]]]) -> str:
    names = sorted(models)
    parts = []

    def table(title: str, cols: list[tuple[str, str]]) -> None:
        lines = [f"### {title}", "", "| model | " + " | ".join(h for h, _ in cols) + " |"]
        lines.append("|---" * (len(cols) + 1) + "|")
        for n in names:
            lines.append(f"| {n} | " + " | ".join(_cell(models[n], k) for _, k in cols) + " |")
        parts.append("\n".join(lines))

    table(
        "Accuracy and calibration (closed-set test)",
        [
            ("macro-F1", "macro_f1"),
            ("accuracy", "accuracy"),
            ("ECE raw", "ece_raw"),
            ("ECE after TS", "ece_ts"),
        ],
    )
    sel = []
    for t in TARGETS:
        sel += [(f"risk @{t:.0%}", f"sel{t}_risk"), (f"coverage @{t:.0%}", f"sel{t}_coverage")]
    table("Selective prediction: realised risk and coverage at a target error rate", sel)
    conf = []
    for a in ALPHAS:
        conf += [
            (f"LAC {1 - a:.0%} coverage", f"lac{a}_coverage"),
            ("mean size", f"lac{a}_size"),
            ("auto share", f"lac{a}_auto_share"),
            ("auto purity", f"lac{a}_auto_purity"),
        ]
    table("Conformal sets and routing", conf)
    table(
        "Novel defects (classes 2 and 5): share auto-classified and detection AUROC",
        [
            ("auto @1% sel.", "sel0.01_novel_auto"),
            ("auto LAC 90%", "lac0.1_novel_auto"),
            ("AUROC MSP", "auroc_msp"),
            ("AUROC energy", "auroc_energy"),
            ("AUROC Mahalanobis", "auroc_mahalanobis"),
            ("AUROC kNN", "auroc_knn"),
        ],
    )
    gated = []
    for policy, label in (
        ("conf", "confidence only"),
        ("knn0.95", "kNN gate"),
        ("mahalanobis0.95", "Mahalanobis gate"),
    ):
        gated += [
            (f"{label}: auto share", f"gate_{policy}_auto_share"),
            ("risk", f"gate_{policy}_risk"),
            ("novel auto", f"gate_{policy}_novel_auto"),
        ]
    if any("gate_conf_auto_share" in m for m in models.values()):
        table(
            "Novelty-gated routing at a 1% target (gates keep 95% of closed validation images)",
            gated,
        )
    shift_keys = sorted(
        {
            k[len("shift_") : -len("_macro_f1")]
            for m in models.values()
            for k in m
            if k.startswith("shift_") and k.endswith("_macro_f1")
        }
    )
    if shift_keys:
        cols = []
        for s in shift_keys:
            cols += [
                (f"{s} F1", f"shift_{s}_macro_f1"),
                (f"{s} risk @1%", f"shift_{s}_sel0.01_risk"),
            ]
        table(
            "Imaging shift: macro-F1 and realised risk at the 1% threshold chosen on clean data",
            cols,
        )
        det = [("clean (false alarm)", "shiftdet_clean_b25")]
        det += [(s, f"shiftdet_{s}_b25") for s in shift_keys]
        table("Shift detection (BBSD): share of 25-image batches flagged at the 5% level", det)
        rec = []
        for s in shift_keys:
            rec += [
                (f"{s} risk", f"recal_{s}_n100_risk"),
                ("coverage", f"recal_{s}_n100_coverage"),
            ]
        table("After recalibrating on 100 reviewed shifted images: risk and coverage at 1%", rec)
    return "\n\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("roots", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    runs = sorted({p.parent for r in args.roots for p in r.rglob("logits.npz")})
    per_run: dict[str, dict[str, Any]] = {}
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seeds: dict[tuple[str, int], list[Path]] = defaultdict(list)
    for run in runs:
        parsed = parse_run(run)
        if parsed is None:
            log.warning("skipping %s: name not recognised", run)
            continue
        model, fold, seed = parsed
        logits = _load(run / "logits.npz")
        assert logits is not None
        res = evaluate_run(
            logits, _load(run / "features.npz"), _load(run / "shift_logits.npz"), args.seed
        )
        res.update(model=model, fold=fold, seed=seed)
        per_run[str(run)] = res
        if seed == 0:
            by_model[model].append(res)
        seeds[(model, fold)].append(run)

    for (model, fold), members in sorted(seeds.items()):
        if len(members) < 2:
            continue
        members = sorted(members, key=lambda p: parse_run(p)[2])  # type: ignore[index]
        logits, shift = ensemble_outputs(members)
        feats = [_load(m / "features.npz") for m in members]
        member_feats = (
            [f for f in feats if f is not None] if all(f is not None for f in feats) else None
        )
        res = evaluate_run(logits, member_feats, shift, args.seed)
        name = f"{model}_ens{len(members)}"
        res.update(model=name, fold=fold, seed=-1)
        per_run[f"{name}_f{fold}"] = res
        by_model[name].append(res)

    if not per_run:
        raise SystemExit("no runs with logits.npz found")
    models = {m: mean_std(rows) for m, rows in by_model.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(
        json.dumps({"runs": per_run, "models": models}, indent=2)
    )
    text = summary_markdown(models)
    (args.out / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
