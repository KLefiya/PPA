"""Build the novelty gate file for an exported SEM classifier and test it on its fold.

Usage:
    python scripts/build_sem_gate.py deploy/dinov2_f0.onnx \
        --data data/processed/carinthia_256.npz --out deploy/dinov2_f0.gate

The model must be exported with its ``features`` output (the default of
``scripts/export_sem_onnx.py``); its ``.json`` names the run whose saved indices
give the fold's train, validation, test and novel images. Embeddings and
probabilities all come from the ONNX model itself, so the gate matches what the
C++ runtime computes (an INT8 copy gets its own gate the same way).

The bank is every training embedding; the cut-off and the confidence threshold
are fitted on the second stratified half of the validation slice (the first half
fitted the temperature already inside the export). Writes the gate file and
``<out>.json`` with the settings and, on the test fold and the held-out novel
classes, the auto share, risk and novel leak with and without the gate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from reliable_adc.sem.data import load_arrays
from reliable_adc.sem.gate import AUTO, NOVEL, REVIEW, build_gate, onnx_outputs
from reliable_adc.sem.reliability import split_validation
from reliable_adc.uncertainty.selective import threshold_for_risk


def _summary(routes: np.ndarray, correct: np.ndarray | None) -> dict[str, float]:
    auto = routes == AUTO
    out = {
        "n": len(routes),
        "auto_share": float(auto.mean()) if len(routes) else float("nan"),
        "novel_share": float((routes == NOVEL).mean()) if len(routes) else float("nan"),
    }
    if correct is not None:
        out["risk"] = float(1 - correct[auto].mean()) if auto.any() else float("nan")
    return out


def evaluate(
    model: Path,
    x: np.ndarray,
    k: int = 10,
    keep: float = 0.95,
    target: float = 0.01,
    threads: int = 4,
) -> tuple[Any, dict[str, Any]]:
    meta = json.loads(model.with_suffix(".json").read_text())
    run = Path(meta["run"])
    with np.load(run / "logits.npz") as z:
        parts = {p: np.asarray(z[f"{p}_index"], dtype=np.int64) for p in ("val", "test", "novel")}
        y = {"val": z["val_y"], "test": z["test_y"]}
    with np.load(run / "features.npz") as z:
        parts["train"] = np.asarray(z["train_index"], dtype=np.int64)
    out = {p: onnx_outputs(model, x[i], threads) for p, i in parts.items() if len(i)}

    _, half = split_validation(y["val"])
    p_val, f_val = out["val"][0][half], out["val"][1][half]
    gate = build_gate(out["train"][1], f_val, p_val, y["val"][half], k, keep, target)
    # confidence-only policy on the same slice, for comparison
    conf_thr = threshold_for_risk(p_val.max(1), p_val.argmax(1) == y["val"][half], target)

    report: dict[str, Any] = {
        "model": str(model),
        "run": str(run),
        "k": k,
        "keep": keep,
        "target": target,
        "n_bank": len(gate.bank),
        "dim": int(gate.bank.shape[1]),
        "cutoff": gate.cutoff,
        "threshold": gate.threshold,
        "confidence_only_threshold": float(conf_thr),
    }
    for p in ("test", "novel"):
        if len(parts[p]) == 0:
            continue
        proba, feats = out[p]
        correct = proba.argmax(1) == y[p] if p == "test" else None
        report[p] = {
            "gated": _summary(gate.route(proba, feats), correct),
            "confidence_only": _summary(np.where(proba.max(1) >= conf_thr, AUTO, REVIEW), correct),
        }
    return gate, report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("model", type=Path)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--keep", type=float, default=0.95)
    ap.add_argument("--target", type=float, default=0.01)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(argv)

    x = load_arrays(args.data).x
    gate, report = evaluate(args.model, x, args.k, args.keep, args.target, args.threads)
    gate.save(args.out)
    args.out.with_name(args.out.name + ".json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
