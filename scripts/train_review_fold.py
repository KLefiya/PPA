"""Train and verify one model on pre-audited development folds."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
import torch
from audit_review_inputs import digest
from prepare_review_folds import row_hash

from reliable_adc.config import load_config
from reliable_adc.data.wm811k import CLASSES
from reliable_adc.splits import load_splits, reserve_calibration
from reliable_adc.training.train import run_name, train


def check_parts(folder, fold, manifest):
    for name in ("wm811k_pad64.npz", "lot.npz", "components.npz"):
        if digest(folder / name) != manifest["files"][name]:
            raise ValueError(f"changed file {name}")
    with np.load(folder / "wm811k_pad64.npz") as z:
        lots, y = z["lot"], z["y"]
    with np.load(folder / "components.npz") as z:
        groups = z["components"]
    split = load_splits(folder / "lot.npz", manifest["fingerprint"])[fold]
    val, cal = reserve_calibration(split, lots, components=groups)
    parts = {"train": split.train, "val": val, "cal": cal, "test": split.test}
    for key, idx in parts.items():
        part = manifest["folds"][fold][key]
        if row_hash(idx) != part["index_sha256"] or min(part["classes"]) < 1:
            raise ValueError(f"{key} indices or class support failed")
    return parts, y


def verify(path, parts, y, fp):
    with np.load(path) as z:
        if str(z["fingerprint"]) != fp:
            raise ValueError("wrong prediction fingerprint")
        for key, idx in parts.items():
            if not np.array_equal(idx, z[key + "_index"]):
                raise ValueError(f"wrong {key} order")
            if key == "train":
                continue
            scores = z[key + "_logits"]
            if scores.shape != (len(idx), len(CLASSES)) or not np.isfinite(scores).all():
                raise ValueError(f"invalid {key} predictions")
            if not np.array_equal(y[idx], z[key + "_y"]):
                raise ValueError(f"wrong {key} labels")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("fold", type=int, choices=range(5))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    folder, fold = args.folder.resolve(), args.fold
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    parts, y = check_parts(folder, fold, manifest)
    cfg = load_config("configs/cnn/base.yaml")
    cfg["data"].update(
        path=str(folder / "wm811k_pad64.npz"),
        splits_dir=str(folder),
        component_path=str(folder / "components.npz"),
    )
    cfg["split"].update(scheme="lot", fold=fold, reserve_calibration=True)
    cfg["train"]["device"] = "cuda"
    cfg["output"]["root"] = "runs/review"
    cfg["protocol_sha256"] = digest(manifest_path)
    out = Path(cfg["output"]["root"]) / run_name(cfg)
    if out.exists() and load_config(out / "config.yaml") != cfg:
        raise ValueError("refusing to resume a different configuration or protocol")
    if not torch.cuda.is_available():
        raise RuntimeError("expected one allocated GPU")
    out = train(cfg)
    verify(out / "logits.npz", parts, y, manifest["fingerprint"])
    result = dict(
        fold=fold,
        job=os.environ.get("SLURM_JOB_ID"),
        protocol_sha256=cfg["protocol_sha256"],
        logits_sha256=digest(out / "logits.npz"),
        gpu=torch.cuda.get_device_name(0),
        peak_memory_bytes=torch.cuda.max_memory_allocated(),
        torch_version=torch.__version__,
        epochs=json.loads((out / "done.json").read_text())["epochs_run"],
        macro_f1=json.loads((out / "metrics.json").read_text())["macro_f1"],
    )
    (out / "verified.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result)


if __name__ == "__main__":
    main()
