"""Validate historical S2/S3 logits and freeze an internal holdout before diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from reliable_adc.data.dedup import map_digest
from reliable_adc.data.wm811k import CLASSES
from reliable_adc.splits import check_split, fingerprint, load_splits


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def holdout(lots: np.ndarray, maps: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Connect lots sharing an exact original map, then sample components by size stratum."""
    ids, group, sizes = np.unique(lots, return_inverse=True, return_counts=True)
    _, first, codes = np.unique(maps, return_index=True, return_inverse=True)
    edges = coo_matrix(
        (np.ones(len(group)), (group, group[first[codes]])), shape=(len(ids), len(ids))
    )
    count, comp = connected_components(edges, directed=False)
    rng = np.random.default_rng(seed)
    mean_size = np.bincount(comp, weights=sizes) / np.bincount(comp)
    strata = np.digitize(mean_size, [5, 10, 15, 20, 25])
    mask = np.zeros(count, dtype=bool)
    for s in np.unique(strata):
        candidates = rng.permutation(np.flatnonzero(strata == s))
        mask[candidates[: round(0.15 * len(candidates))]] = True
    return mask[comp[group]], comp[group]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True, help="historical project, read only")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    root, out = args.root, args.out
    out.mkdir(parents=True, exist_ok=False)
    data = root / "data/processed/wm811k_pad64.npz"
    raw = data.with_name("wm811k_canonical.npz")
    with np.load(data, allow_pickle=False) as a:
        y, lots, source = a["y"], a["lot"], a["source_index"]
    fp = fingerprint(source)
    if not (len(y) == 169778 and fp == "3d122abfab1b3784" and len(np.unique(lots)) == 10762):
        raise ValueError("unexpected WM build")
    with np.load(raw, allow_pickle=False) as c:
        flat, offsets, shapes = c["flat"], c["offsets"], c["shapes"]
        if not (np.array_equal(c["label"][source], y) and np.array_equal(c["lot"][source], lots)):
            raise ValueError("canonical rows disagree")
        maps = np.array(
            [map_digest(flat[offsets[i] : offsets[i + 1]].reshape(shapes[i])) for i in source]
        )
    del flat
    sealed, components = holdout(lots, maps, 20261214)
    if (
        np.intersect1d(maps[sealed], maps[~sealed]).size
        or np.intersect1d(lots[sealed], lots[~sealed]).size
    ):
        raise ValueError("holdout overlap")
    np.savez_compressed(
        out / "protocol.npz",
        sealed=sealed,
        components=components,
        map_hash=maps,
        fingerprint=np.array(fp),
    )
    report = dict(
        fingerprint=fp,
        rows=len(y),
        lots=len(np.unique(lots)),
        data_sha256=digest(data),
        canonical_sha256=digest(raw),
        heldout_rows=int(sealed.sum()),
        heldout_lots=len(np.unique(lots[sealed])),
        heldout_sha256=hashlib.sha256(
            np.asarray(source[sealed], dtype="<i8").tobytes()
        ).hexdigest(),
        components=len(np.unique(components)),
        seed=20261214,
        runs={},
        splits={},
    )
    for scheme in ("lot", "official"):
        path = root / f"data/splits/{scheme}.npz"
        report["splits"][scheme] = digest(path)
        splits = load_splits(path, fp)
        if scheme == "lot" and not np.array_equal(
            np.sort(np.concatenate([s.test for s in splits])), np.arange(len(y))
        ):
            raise ValueError("S2 test sets must partition all rows")
        for i in range(5):
            fold, seed = (i, 0) if scheme == "lot" else (0, i)
            split = splits[fold]
            check_split(split, len(y), lots)
            name = f"{scheme}_f{fold}_ce_s{seed}"
            run = root / "runs/cnn" / name
            cfg = yaml.safe_load((run / "config.yaml").read_text())
            if not (
                (run / "done.json").is_file()
                and cfg["seed"] == seed
                and cfg["loss"]["name"] == "ce"
                and cfg["split"]["fold"] == fold
                and cfg["split"]["scheme"] == scheme
                and Path(cfg["data"]["path"]).name == data.name
                and cfg["model"]["arch"] == "resnet18"
            ):
                raise ValueError(f"{name} config mismatch")
            logit = run / "logits.npz"
            with np.load(logit, allow_pickle=False) as z:
                for part in ("val", "test"):
                    idx = split.part(part)
                    scores = z[f"{part}_logits"]
                    if not (
                        np.array_equal(idx, z[f"{part}_index"])
                        and np.array_equal(y[idx], z[f"{part}_y"])
                        and scores.shape == (len(idx), len(CLASSES))
                        and np.isfinite(scores).all()
                    ):
                        raise ValueError(f"{name} {part} mismatched rows or scores")
            item = dict(
                rows=len(split.test),
                lots=len(np.unique(lots[split.test])),
                logit_sha256=digest(logit),
                config_sha256=digest(run / "config.yaml"),
                shared_exact_maps=int(np.intersect1d(maps[split.train], maps[split.test]).size),
            )
            if scheme == "official":
                result = json.loads((root / "runs/uncertainty" / f"{name}.json").read_text())
                (row,) = [
                    r["test"]
                    for r in result["selective"]
                    if r["delta"] is None and r["target_risk"] == 0.01
                ]
                if row["n"] != len(split.test):
                    raise ValueError("S3 test count mismatch")
                item["legacy_empirical"] = dict(
                    accepted=row["n_accepted"],
                    risk=row["risk"],
                    errors=round(row["n_accepted"] * row["risk"]),
                )
            report["runs"][name] = item
            print(name, item, flush=True)
    (out / "inventory.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
