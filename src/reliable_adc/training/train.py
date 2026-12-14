"""Train one CNN on one fold, with checkpoint/resume, and save val/test logits.

A run directory holds everything needed to audit or resume it:

    config.yaml     fully resolved config
    last.pt         latest checkpoint (model, optimiser, scheduler, scaler, RNG, history)
    best.pt         weights with the best validation macro-F1
    history.jsonl   one line per epoch
    logits.npz      val/test logits of the best model (input to calibration in M2)
    metrics.json    test metrics with a lot-bootstrap CI for macro-F1
    done.json       written last; a run that has it is skipped when resubmitted
"""

from __future__ import annotations

import json
import logging
import math
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from reliable_adc.config import save_config
from reliable_adc.data.processed import WaferArrays
from reliable_adc.data.wm811k import CLASSES
from reliable_adc.metrics import classification_report, lot_bootstrap_ci, macro_f1
from reliable_adc.models import build_model
from reliable_adc.splits import fingerprint, load_splits, reserve_calibration
from reliable_adc.training.data import DeviceBatcher, one_hot, random_dihedral
from reliable_adc.training.losses import build_loss
from reliable_adc.utils.seed import seed_everything

log = logging.getLogger(__name__)


def run_name(cfg: dict[str, Any]) -> str:
    if cfg["output"].get("name"):
        return str(cfg["output"]["name"])
    s = cfg["split"]
    tag = "_heldout" if s.get("reserve_calibration") else ""
    return f"{s['scheme']}_f{s['fold']}_{cfg['loss']['name']}{tag}_s{cfg['seed']}"


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def native_bf16_supported() -> bool:
    """True only if the GPU runs bf16 in hardware (Ampere, sm_80, and newer).

    ``torch.cuda.is_bf16_supported()`` defaults to ``including_emulation=True`` and
    returns True on V100 (sm_70), where bf16 is emulated in software. On Myriad that
    made V100 epochs 25-60x slower than on A100, so emulation is excluded explicitly.
    """
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:  # older torch without the argument
        major, _ = torch.cuda.get_device_capability()
        return major >= 8


def _autocast(device: torch.device, enabled: bool) -> tuple[Any, torch.dtype | None]:
    if not enabled or device.type != "cuda":
        return nullcontext(), None
    dtype = torch.bfloat16 if native_bf16_supported() else torch.float16
    return torch.autocast("cuda", dtype=dtype), dtype


@torch.no_grad()
def predict_logits(model: nn.Module, batcher: DeviceBatcher, amp: bool) -> np.ndarray:
    model.eval()
    ctx, _ = _autocast(batcher.device, amp)
    out = []
    for xb, _ in batcher.batches(shuffle=False):
        with ctx:
            out.append(model(one_hot(xb)).float().cpu())
    return torch.cat(out).numpy()


def _lr_lambda(total_steps: int, warmup_steps: int):
    def f(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return f


def _restore_scaler(scaler: torch.amp.GradScaler, saved: dict) -> None:
    """Restore GradScaler state, tolerating a change of mixed-precision mode.

    A checkpoint written under bf16 (or without AMP) holds an empty scaler
    state, which an enabled scaler refuses to load. That happens when a run
    started before the V100 fp16 fix resumes in fp16; keep the fresh scaler.
    """
    if saved:
        scaler.load_state_dict(saved)
    elif scaler.is_enabled():
        log.info("checkpoint has no GradScaler state; starting a fresh scaler")


def train(cfg: dict[str, Any]) -> Path:
    """Train according to ``cfg`` and return the run directory."""
    out = Path(cfg["output"]["root"]) / run_name(cfg)
    heldout = bool(cfg["split"].get("reserve_calibration"))
    if heldout and cfg["output"].get("name"):
        out = out.with_name(out.name + "_heldout")
    if (out / "done.json").exists():
        log.info("%s already finished; skipping", out)
        return out
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "config.yaml")

    seed_everything(int(cfg["seed"]))
    tcfg = cfg["train"]
    device = resolve_device(tcfg.get("device", "auto"))
    amp = bool(tcfg.get("amp", True))

    arrays = WaferArrays.load(cfg["data"]["path"])
    splits = load_splits(
        Path(cfg["data"]["splits_dir"]) / f"{cfg['split']['scheme']}.npz",
        fingerprint(arrays.source_index),
    )
    split = splits[int(cfg["split"]["fold"])]
    groups = arrays.lot
    cal: np.ndarray | None
    if cfg["data"].get("component_path"):
        if not heldout:
            raise ValueError("component splits require reserved calibration")
        with np.load(cfg["data"]["component_path"]) as z:
            if str(z["fingerprint"]) != fingerprint(arrays.source_index):
                raise ValueError("component rows do not match the training arrays")
            groups = z["components"]
        dev, cal = reserve_calibration(split, arrays.lot, components=groups)
    else:
        dev, cal = reserve_calibration(split, arrays.lot) if heldout else (split.val, None)
    k = len(CLASSES)
    bs = int(tcfg["batch_size"])
    train_b = DeviceBatcher(arrays.x, arrays.y, split.train, bs, device)
    val_b = DeviceBatcher(arrays.x, arrays.y, dev, 2 * bs, device)
    test_b = DeviceBatcher(arrays.x, arrays.y, split.test, 2 * bs, device)
    log.info("device %s | train %d val %d test %d", device, len(train_b), len(val_b), len(test_b))

    model = build_model(cfg["model"], k).to(device)
    counts = torch.bincount(train_b.y.cpu(), minlength=k)
    criterion = build_loss(cfg["loss"], counts).to(device)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg["weight_decay"])
    )
    epochs = int(tcfg["epochs"])
    steps = epochs * train_b.n_batches()
    warmup = max(1, int(float(tcfg.get("warmup_epochs", 1)) * train_b.n_batches()))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, _lr_lambda(steps, warmup))
    ctx, amp_dtype = _autocast(device, amp)
    if device.type == "cuda":
        log.info("GPU %s | mixed precision: %s", torch.cuda.get_device_name(device), amp_dtype)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    gen = torch.Generator().manual_seed(int(cfg["seed"]))

    start_epoch, best_f1, bad_epochs, history = 0, -1.0, 0, []
    if (out / "last.pt").exists():
        # Load on the CPU: the generator state must stay a CPU ByteTensor, and
        # load_state_dict moves model and optimiser tensors to the model's device.
        state = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        scheduler.load_state_dict(state["scheduler"])
        _restore_scaler(scaler, state["scaler"])
        gen.set_state(state["generator"])
        start_epoch, best_f1 = state["epoch"] + 1, state["best_f1"]
        bad_epochs, history = state["bad_epochs"], state["history"]
        log.info("resumed from epoch %d (best val macro-F1 %.4f)", start_epoch, best_f1)

    patience = int(tcfg.get("patience", epochs))
    augment = tcfg.get("augment", "d4") == "d4"
    for epoch in range(start_epoch, epochs):
        if bad_epochs >= patience:
            log.info("early stopping before epoch %d", epoch)
            break
        model.train()
        t0, total, seen = time.time(), 0.0, 0
        for xb, yb in train_b.batches(shuffle=True, generator=gen):
            if augment:
                xb = random_dihedral(xb, gen)
            with ctx:
                loss = criterion(model(one_hot(xb)).float(), yb)
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            scheduler.step()
            total += loss.item() * len(yb)
            seen += len(yb)

        val_logits = predict_logits(model, val_b, amp)
        val_f1 = macro_f1(val_b.y.cpu().numpy(), val_logits.argmax(1), k)
        record = {
            "epoch": epoch,
            "train_loss": total / seen,
            "val_macro_f1": val_f1,
            "lr": scheduler.get_last_lr()[0],
            "seconds": time.time() - t0,
        }
        history.append(record)
        log.info("epoch %d: %s", epoch, json.dumps(record))
        if val_f1 > best_f1:
            best_f1, bad_epochs = val_f1, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad_epochs += 1
        torch.save(
            {
                "model": model.state_dict(),
                "optimiser": optimiser.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "generator": gen.get_state(),
                "epoch": epoch,
                "best_f1": best_f1,
                "bad_epochs": bad_epochs,
                "history": history,
            },
            out / "last.pt",
        )
    with (out / "history.jsonl").open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in history)

    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))
    val_logits = predict_logits(model, val_b, amp)
    test_logits = predict_logits(model, test_b, amp)
    y_test = test_b.y.cpu().numpy()
    extra = {}
    if cal is not None:
        cal_b = DeviceBatcher(arrays.x, arrays.y, cal, 2 * bs, device)
        extra = {
            "cal_logits": predict_logits(model, cal_b, amp),
            "cal_y": arrays.y[cal],
            "cal_index": cal,
        }
    np.savez_compressed(
        out / "logits.npz",
        val_logits=val_logits,
        val_y=val_b.y.cpu().numpy(),
        val_index=dev,
        train_index=split.train,
        fingerprint=np.asarray(fingerprint(arrays.source_index)),
        **extra,
        test_logits=test_logits,
        test_y=y_test,
        test_index=split.test,
    )
    proba = torch.softmax(torch.from_numpy(test_logits), dim=1).numpy()
    report = classification_report(y_test, proba, CLASSES)
    pred = proba.argmax(1)
    _, lo, hi = lot_bootstrap_ci(
        lambda idx: macro_f1(y_test[idx], pred[idx], k), groups[split.test], seed=0
    )
    report["macro_f1_ci95"] = [lo, hi]
    report["best_val_macro_f1"] = best_f1
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    (out / "done.json").write_text(json.dumps({"epochs_run": len(history)}))
    log.info("test macro-F1 %.4f [%.4f, %.4f] -> %s", report["macro_f1"], lo, hi, out)
    return out
