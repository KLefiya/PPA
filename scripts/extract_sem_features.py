"""Frozen pre-trained embeddings of every Carinthia image (for few-shot probes).

Usage:
    python scripts/extract_sem_features.py --data data/processed/carinthia_256.npz \
        --arch dinov2_vits14 --out runs/sem/features
Writes ``<out>/<arch>.npz`` with ``features`` (n, d) float32 and the image names.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch

from reliable_adc.sem.augment import to_input
from reliable_adc.sem.data import load_arrays
from reliable_adc.sem.models import ARCHS, build_backbone
from reliable_adc.training.train import _autocast, resolve_device

log = logging.getLogger("extract_sem_features")


@torch.no_grad()
def extract(
    x: np.ndarray, arch: str, size: int, batch_size: int, device: torch.device, pretrained: bool
) -> np.ndarray:
    net, _ = build_backbone(arch, pretrained, size)
    net = net.to(device).eval()
    ctx, _ = _autocast(device, True)
    out = []
    for start in range(0, len(x), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(x[start : start + batch_size])).to(device)
        with ctx:
            out.append(net(to_input(xb, size)).float().cpu())
    return torch.cat(out).numpy()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--arch", choices=ARCHS, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--no-pretrained", action="store_true", help="random weights (tests)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    arrays = load_arrays(args.data)
    feats = extract(
        arrays.x, args.arch, args.image_size, args.batch_size, resolve_device(args.device),
        not args.no_pretrained,
    )  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / f"{args.arch}.npz", features=feats, name=arrays.name)
    log.info("%s: %s -> %s", args.arch, feats.shape, args.out)


if __name__ == "__main__":
    main()
