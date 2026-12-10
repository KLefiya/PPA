"""Aggregate per-fold results into tables."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

DEFAULT_METRICS = ("macro_f1", "balanced_accuracy", "accuracy", "ece", "nll")


def aggregate(
    records: Iterable[Mapping[str, Any]], metrics: Sequence[str] = DEFAULT_METRICS
) -> dict[str, dict[str, dict[str, float]]]:
    """Mean and standard deviation over folds, per scheme.

    Each record needs ``scheme`` and ``metrics`` (a dict containing ``metrics``).
    """
    by_scheme: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in records:
        by_scheme[r["scheme"]].append(r["metrics"])
    out: dict[str, dict[str, dict[str, float]]] = {}
    for scheme, rows in by_scheme.items():
        out[scheme] = {}
        for m in metrics:
            values = np.array([row[m] for row in rows], dtype=float)
            out[scheme][m] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "n_folds": len(values),
            }
    return out


def markdown_table(
    summary: Mapping[str, Mapping[str, Mapping[str, float]]],
    metrics: Sequence[str] = DEFAULT_METRICS,
    scheme_order: Sequence[str] = ("random", "lot", "official"),
) -> str:
    """Render :func:`aggregate` output as a Markdown table (mean ± std over folds)."""
    schemes = [s for s in scheme_order if s in summary] + sorted(
        s for s in summary if s not in scheme_order
    )
    lines = ["| scheme | folds | " + " | ".join(metrics) + " |"]
    lines.append("|---" * (len(metrics) + 2) + "|")
    for s in schemes:
        cells = []
        for m in metrics:
            v = summary[s][m]
            cell = f"{v['mean']:.4f}"
            if v["n_folds"] > 1:
                cell += f" ± {v['std']:.4f}"
            cells.append(cell)
        n = next(iter(summary[s].values()))["n_folds"]
        lines.append(f"| {s} | {n} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
