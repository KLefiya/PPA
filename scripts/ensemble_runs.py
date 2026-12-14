"""Combine finished CNN runs that differ only in seed into deep-ensemble runs.

For every group ``<base>_s<seed>`` with at least ``--min-members`` finished runs,
write ``<root>/<base>_ens<n>/`` holding ``logits.npz`` (log of the mean softmax),
``config.yaml`` (seed 0's config, marked as an ensemble) and ``done.json``.
``evaluate_uncertainty.py`` then treats each ensemble like one more run.

Usage:
    python scripts/ensemble_runs.py runs/cnn
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from reliable_adc.uncertainty.ensemble import mean_proba_logits, member_disagreement, split_seed

log = logging.getLogger("ensemble_runs")
SHARED = (
    "val_y",
    "val_index",
    "test_y",
    "test_index",
    "train_index",
    "fingerprint",
    "cal_y",
    "cal_index",
)


def build_ensembles(root: Path, min_members: int = 2) -> list[Path]:
    groups: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for path in sorted(root.glob("*/logits.npz")):
        run = path.parent
        parsed = split_seed(run.name)
        if parsed is None or not (run / "done.json").exists():
            continue
        groups[parsed[0]].append((parsed[1], run))

    written = []
    for base, members in sorted(groups.items()):
        if len(members) < min_members:
            continue
        members.sort()
        zs = [np.load(run / "logits.npz") for _, run in members]
        for key in SHARED:
            if any(key in z for z in zs) and (
                not all(key in z for z in zs)
                or not all(np.array_equal(z[key], zs[0][key]) for z in zs[1:])
            ):
                raise ValueError(f"{base}: members disagree on {key}; not the same split")
        out = root / f"{base}_ens{len(members)}"
        out.mkdir(exist_ok=True)
        payload: dict[str, Any] = {key: zs[0][key] for key in SHARED if key in zs[0]}
        for part in ("val", "cal", "test") if "cal_index" in payload else ("val", "test"):
            logits = [z[f"{part}_logits"] for z in zs]
            payload[f"{part}_logits"] = mean_proba_logits(logits).astype(np.float32)
            payload[f"{part}_disagreement"] = member_disagreement(logits).astype(np.float32)
        np.savez_compressed(out / "logits.npz", **payload)
        cfg = yaml.safe_load((members[0][1] / "config.yaml").read_text())
        cfg["ensemble"] = {"members": [run.name for _, run in members]}
        cfg.setdefault("output", {})["name"] = out.name
        (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        (out / "done.json").write_text(json.dumps({"members": len(members)}))
        log.info("%s: %d members", out.name, len(members))
        written.append(out)
    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", type=Path, help="directory of CNN runs (runs/cnn)")
    parser.add_argument("--min-members", type=int, default=2)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    build_ensembles(args.root, args.min_members)


if __name__ == "__main__":
    main()
