"""Train the U-Net on one Carinthia-S fold and score it against expert masks.

Writes, under ``output.root/<name>``: ``pred_masks.npz`` (binary test masks at the
cache resolution, with test indices), ``metrics.json`` (Dice and IoU on images with a
defect, per class; share of empty predictions on class 6) and ``done.json``.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from reliable_adc.config import save_config
from reliable_adc.sem.augment import to_input
from reliable_adc.sem.classical import dice_iou
from reliable_adc.sem.data import load_arrays, load_folds
from reliable_adc.sem.unet import UNet, dice_bce_loss
from reliable_adc.training.train import _autocast, _lr_lambda, resolve_device
from reliable_adc.utils.seed import seed_everything

log = logging.getLogger(__name__)


def joint_dihedral(
    x: torch.Tensor, m: torch.Tensor, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """The same random rotation/flip for each image and its mask."""
    k = int(torch.randint(0, 4, (1,), generator=generator))
    flip = bool(torch.randint(0, 2, (1,), generator=generator))
    x, m = torch.rot90(x, k, dims=(-2, -1)), torch.rot90(m, k, dims=(-2, -1))
    if flip:
        x, m = torch.flip(x, dims=(-1,)), torch.flip(m, dims=(-1,))
    return x, m


@torch.no_grad()
def predict_masks(
    model: UNet, x: np.ndarray, device: torch.device, bs: int, amp: bool
) -> np.ndarray:
    model.eval()
    ctx, _ = _autocast(device, amp)
    out = []
    for s in range(0, len(x), bs):
        xb = torch.from_numpy(np.ascontiguousarray(x[s : s + bs])).to(device)
        with ctx:
            logits = model(to_input(xb, xb.shape[-1])).float()
        out.append((logits[:, 0] > 0).to(torch.uint8).cpu())
    return torch.cat(out).numpy()


def mean_dice(pred: np.ndarray, true: np.ndarray) -> float:
    has = true.reshape(len(true), -1).any(1)
    if not has.any():
        return float("nan")
    return float(np.mean([dice_iou(p, t)[0] for p, t in zip(pred[has], true[has], strict=True)]))


def train_unet(cfg: dict[str, Any]) -> Path:
    name = cfg["output"].get("name") or f"unet_f{cfg['split']['fold']}_s{cfg['seed']}"
    out = Path(cfg["output"]["root"]) / name
    if (out / "done.json").exists():
        log.info("%s already finished; skipping", out)
        return out
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "config.yaml")
    seed_everything(int(cfg["seed"]))
    tcfg = cfg["train"]
    device = resolve_device(tcfg.get("device", "auto"))
    amp = bool(tcfg.get("amp", True))

    arrays = load_arrays(Path(cfg["data"]["path"]))
    if arrays.mask is None:
        raise ValueError("segmentation needs Carinthia-S masks in the arrays file")
    fold = load_folds(Path(cfg["data"]["folds"]), arrays)[int(cfg["split"]["fold"])]
    x = torch.from_numpy(arrays.x[fold.train]).to(device)
    m = torch.from_numpy(arrays.mask[fold.train]).float().to(device)
    bs = int(tcfg["batch_size"])

    model = UNet(pretrained=bool(cfg["model"].get("pretrained", True))).to(device)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg["weight_decay"])
    )
    n_batches = (len(x) + bs - 1) // bs
    epochs = int(tcfg["epochs"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimiser, _lr_lambda(epochs * n_batches, n_batches)
    )
    ctx, amp_dtype = _autocast(device, amp)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    gen = torch.Generator().manual_seed(int(cfg["seed"]))

    best, bad, history = -1.0, 0, []
    patience = int(tcfg.get("patience", epochs))
    for epoch in range(epochs):
        if bad >= patience:
            break
        model.train()
        t0, total = time.time(), 0.0
        order = torch.randperm(len(x), generator=gen).to(device)
        for s in range(0, len(x), bs):
            idx = order[s : s + bs]
            xb, mb = joint_dihedral(x[idx], m[idx], gen)
            with ctx:
                logits = model(to_input(xb, xb.shape[-1])).float()
            loss = dice_bce_loss(logits[:, 0], mb)
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            scheduler.step()
            total += loss.item() * len(idx)
        val_dice = mean_dice(
            predict_masks(model, arrays.x[fold.val], device, 2 * bs, amp), arrays.mask[fold.val]
        )
        history.append(
            {
                "epoch": epoch,
                "loss": total / len(x),
                "val_dice": val_dice,
                "seconds": time.time() - t0,
            }
        )
        log.info("epoch %d: %s", epoch, json.dumps(history[-1]))
        if val_dice > best:
            best, bad = val_dice, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1

    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))
    pred = predict_masks(model, arrays.x[fold.test], device, 2 * bs, amp)
    true = arrays.mask[fold.test]
    labels = arrays.label[fold.test]
    has = true.reshape(len(true), -1).any(1)
    scores = np.array([dice_iou(p, t) for p, t in zip(pred, true, strict=True)])
    empty_pred = np.asarray(~pred.reshape(len(pred), -1).any(1))
    metrics = {
        "dice_mean_defect_images": float(scores[has, 0].mean()),
        "iou_mean_defect_images": float(scores[has, 1].mean()),
        "dice_by_label": {
            str(k): float(scores[(labels == k) & has, 0].mean()) for k in np.unique(labels[has])
        },
        "empty_prediction_rate_on_empty_masks": float(empty_pred[~has].mean())
        if (~has).any()
        else None,
        "best_val_dice": best,
        "epochs_run": len(history),
    }
    np.savez_compressed(out / "pred_masks.npz", masks=pred, index=fold.test)
    with (out / "history.jsonl").open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in history)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "done.json").write_text(json.dumps({"epochs_run": len(history)}))
    log.info("test Dice %.4f -> %s", metrics["dice_mean_defect_images"], out)
    return out
