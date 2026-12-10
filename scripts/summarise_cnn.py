"""Collect finished CNN runs into one table per model, loss and input data.

Usage:
    python scripts/summarise_cnn.py runs/cnn > runs/cnn/summary.md
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import yaml

from reliable_adc.reporting import aggregate, markdown_table


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)

    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for metrics_path in sorted(args.root.glob("*/metrics.json")):
        cfg = yaml.safe_load((metrics_path.parent / "config.yaml").read_text())
        data = Path(cfg["data"]["path"]).stem
        key = f"{cfg['model']['arch']} / {cfg['loss']['name']} / {data}"
        groups[key].append(
            {"scheme": cfg["split"]["scheme"], "metrics": json.loads(metrics_path.read_text())}
        )
    if not groups:
        raise SystemExit(f"no finished runs under {args.root}")
    for key, records in sorted(groups.items()):
        print(f"### {key}\n\n{markdown_table(aggregate(records))}\n")


if __name__ == "__main__":
    main()
