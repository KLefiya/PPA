"""How the near-duplicate groups change with the dHash radius (CPU, seconds).

The default radius (8 of 256 bits) gave one group of 206 images, which may be
chaining unrelated images. This recomputes the groups at several radii on the
prepared cache and reports, per radius: groups with more than one image, images in
them, the largest group, its diameter in bits (largest pairwise distance inside it:
far above the radius means a chain, not a cluster) and groups mixing labels.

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

from reliable_adc.sem.data import load_arrays
from reliable_adc.sem.near_duplicates import dhash, group_near_duplicates, hamming_matrix


def sweep(
    images: np.ndarray, labels: np.ndarray, radii: list[int], hash_size: int = 16
) -> list[dict[str, Any]]:
    bits = np.stack([dhash(im, hash_size) for im in images])
    dist = hamming_matrix(bits)
    rows = []
    for r in radii:
        groups = group_near_duplicates(list(images), radius=r, hash_size=hash_size)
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
    arrays = load_arrays(args.data)
    rows = sweep(arrays.x, arrays.label, args.radii)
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
