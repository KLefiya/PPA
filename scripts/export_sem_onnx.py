"""Export a finished SEM run to ONNX (uint8 [N, 256, 256] -> calibrated probabilities).

Usage:
    python scripts/export_sem_onnx.py runs/sem/dinov2_vits14_f0_weighted_ce_s0 \
        --out deploy/dinov2_f0.onnx

The temperature is fitted exactly as the reliability layer fits it (first stratified
half of the validation slice), so the deployed probabilities are the calibrated ones
the routing thresholds were chosen on. ``--temperature 1`` exports raw softmax.
The graph also outputs the penultimate embedding (``features``) for the novelty
gate; ``--no-features`` leaves it out.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from reliable_adc.config import load_config
from reliable_adc.sem.data import CLASS_NAMES
from reliable_adc.sem.export import DeployModel, export_onnx
from reliable_adc.sem.models import build_sem_model
from reliable_adc.sem.reliability import split_validation
from reliable_adc.uncertainty.calibration import fit_temperature

log = logging.getLogger("export_sem_onnx")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--temperature", type=float, default=None, help="default: fit on validation")
    ap.add_argument("--no-features", action="store_true", help="export probabilities only")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    cfg = load_config(args.run / "config.yaml")
    size = int(cfg["model"].get("image_size", 224))
    model = build_sem_model({**cfg["model"], "pretrained": False}, len(CLASS_NAMES), size)
    model.load_state_dict(torch.load(args.run / "best.pt", map_location="cpu", weights_only=True))
    temperature = args.temperature
    if temperature is None:
        with np.load(args.run / "logits.npz") as z:
            half_t, _ = split_validation(z["val_y"])
            temperature = fit_temperature(z["val_logits"][half_t], z["val_y"][half_t])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    export_onnx(DeployModel(model, size, temperature, with_features=not args.no_features), args.out)
    meta = {
        "run": str(args.run),
        "arch": cfg["model"]["arch"],
        "image_size": size,
        "temperature": float(temperature),
        "classes": list(CLASS_NAMES),
        "input": "uint8 [N, 256, 256], border-cropped and INTER_AREA-resized",
        "outputs": ["proba"] if args.no_features else ["proba", "features"],
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    log.info("exported %s (T=%.3f) -> %s", cfg["model"]["arch"], temperature, args.out)


if __name__ == "__main__":
    main()
