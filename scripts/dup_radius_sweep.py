"""How the near-duplicate groups change with the dHash radius (CPU, seconds).

The default radius (8 of 256 bits) gave one group of 206 images, which may be
chaining unrelated images. This regroups the dHash bits that the prepare script
stored (computed on the full-resolution cropped images, so radius 8 reproduces the
main groups exactly) at several radii, and reports, per radius: groups with more
than one image, images in them, the largest group, its diameter in bits (largest
pairwise distance inside it: far above the radius means a chain, not a cluster)
and groups mixing labels.

Usage:
    python scripts/dup_radius_sweep.py --data data/processed/carinthia_256.npz \
        --out runs/dup_radius_sweep
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from reliable_adc.sem.near_duplicates import groups_from_bits, hamming_matrix


def sweep(bits: np.ndarray, labels: np.ndarray, radii: list[int]) -> list[dict[str, Any]]:
    dist = hamming_matrix(bits)
    rows = []
    for r in radii:
        groups = groups_from_bits(bits, r)
        sizes = np.bincount(groups)
        multi = np.flatnonzero(sizes > 1)
        big = int(sizes.argmax())
        members = np.flatnonzero(groups == big)
        mixed = sum(1 for g in multi if len(np.unique(labels[groups == g])) > 1)
        rows.append(
            {
                "radius": r,
                "groups_gt1": len(multi),
                "images_in_groups": int(sizes[multi].sum()),
                "largest_group": int(sizes.max()),
                "largest_group_diameter_bits": int(dist[np.ix_(members, members)].max()),
                "mixed_label_groups": int(mixed),
            }
        )
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--radii", type=int, nargs="+", default=[0, 2, 4, 6, 8, 10, 12])
    args = ap.parse_args(argv)
    with np.load(args.data) as z:
        if "dhash" not in z.files:
            raise SystemExit(f"{args.data} has no dhash bits; re-run prepare_carinthia.py")
        bits, labels = z["dhash"], z["label"]
    rows = sweep(bits, labels, args.radii)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "sweep.json").write_text(json.dumps(rows, indent=2))
    keys = list(rows[0])
    lines = ["| " + " | ".join(keys) + " |", "|---" * len(keys) + "|"]
    lines += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    text = "\n".join(lines) + "\n"
    (args.out / "sweep.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
