"""Train or fine-tune a classifier on one Carinthia fold.

Writes, under ``output.root/<name>``:

    logits.npz        val/test/novel logits of the best epoch (input to the reliability layer)
    features.npz      penultimate embeddings for train/val/test/novel (novelty scores)
    shift_logits.npz  test logits under each imaging corruption and severity
    metrics.json      test metrics, plus macro-F1 under each corruption
    done.json         written last; a finished run is skipped when resubmitted

The loop follows ``training/train.py``: whole splits on the GPU, mixed precision
(bf16 on A100, fp16 with loss scaling on V100), per-epoch checkpoints and resume,
early stopping on validation macro-F1.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from reliable_adc.config import save_config
from reliable_adc.metrics import classification_report, macro_f1
from reliable_adc.sem.augment import augment, to_input
from reliable_adc.sem.corruptions import CORRUPTIONS, SEVERITIES, corrupt
from reliable_adc.sem.data import CLASS_NAMES, load_arrays, load_folds
from reliable_adc.sem.models import SemClassifier, build_sem_model, param_groups
from reliable_adc.training.data import DeviceBatcher
from reliable_adc.training.losses import build_loss
from reliable_adc.training.train import _autocast, _lr_lambda, _restore_scaler, resolve_device
from reliable_adc.utils.seed import seed_everything

log = logging.getLogger(__name__)


def run_name(cfg: dict[str, Any]) -> str:
    if cfg["output"].get("name"):
        return str(cfg["output"]["name"])
    shots = cfg["split"].get("shots_per_class")
    tag = f"shots{shots}" if shots else cfg["loss"]["name"]
    return f"{cfg['model']['arch']}_f{cfg['split']['fold']}_{tag}_s{cfg['seed']}"


@torch.no_grad()
def predict(
    model: SemClassifier, batcher: DeviceBatcher, size: int, amp: bool
) -> tuple[np.ndarray, np.ndarray]:
    """``(logits, features)`` for every row of ``batcher``, in order."""
    model.eval()
    ctx, _ = _autocast(batcher.device, amp)
    logits, feats = [], []
    for xb, _ in batcher.batches(shuffle=False):
        with ctx:
            f = model.features(to_input(xb, size))
            logits.append(model.head(f).float().cpu())
            feats.append(f.float().cpu())
    if not logits:
        return np.zeros((0, model.head.out_features)), np.zeros((0, model.n_features))
    return torch.cat(logits).numpy(), torch.cat(feats).numpy()


def train_sem(cfg: dict[str, Any]) -> Path:
    out = Path(cfg["output"]["root"]) / run_name(cfg)
    if (out / "done.json").exists():
        log.info("%s already finished; skipping", out)
        return out
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "config.yaml")

    seed_everything(int(cfg["seed"]))
    tcfg = cfg["train"]
    device = resolve_device(tcfg.get("device", "auto"))
    amp = bool(tcfg.get("amp", True))
    size = int(cfg["model"].get("image_size", 224))

    arrays = load_arrays(Path(cfg["data"]["path"]))
    fold = load_folds(Path(cfg["data"]["folds"]), arrays)[int(cfg["split"]["fold"])]
    y = np.where(arrays.y >= 0, arrays.y, 0)  # novel rows get a dummy label, never trained on
    train_index = fold.train
    shots = cfg["split"].get("shots_per_class")
    if shots:
        rng = np.random.default_rng(int(cfg["seed"]))
        train_index = np.concatenate(
            [
                rng.choice(
                    fold.train[y[fold.train] == c],
                    min(int(shots), int((y[fold.train] == c).sum())),
                    replace=False,
                )
                for c in range(len(CLASS_NAMES))
            ]
        )
    bs = int(tcfg["batch_size"])
    train_b = DeviceBatcher(arrays.x, y, train_index, bs, device)
    val_b = DeviceBatcher(arrays.x, y, fold.val, 2 * bs, device)
    test_b = DeviceBatcher(arrays.x, y, fold.test, 2 * bs, device)
    novel_b = DeviceBatcher(arrays.x, y, fold.novel, 2 * bs, device)
    log.info(
        "device %s | train %d val %d test %d novel %d",
        device,
        len(train_b),
        len(val_b),
        len(test_b),
        len(novel_b),
    )

    k = len(CLASS_NAMES)
    model = build_sem_model(cfg["model"], k, size).to(device)
    counts = torch.bincount(train_b.y.cpu(), minlength=k)
    criterion: nn.Module = build_loss(cfg["loss"], counts).to(device)
    optimiser = torch.optim.AdamW(
        param_groups(model, float(tcfg["lr"]), float(tcfg.get("backbone_lr_mult", 1.0))),
        weight_decay=float(tcfg["weight_decay"]),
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
    strength = float(tcfg.get("augment_strength", 1.0))
    for epoch in range(start_epoch, epochs):
        if bad_epochs >= patience:
            log.info("early stopping before epoch %d", epoch)
            break
        model.train()
        t0, total, seen = time.time(), 0.0, 0
        for xb, yb in train_b.batches(shuffle=True, generator=gen):
            if strength > 0:
                xb = augment(xb, gen, strength)
            with ctx:
                loss = criterion(model(to_input(xb, size)).float(), yb)
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            scheduler.step()
            total += loss.item() * len(yb)
            seen += len(yb)
        val_logits, _ = predict(model, val_b, size, amp)
        val_f1 = macro_f1(val_b.y.cpu().numpy(), val_logits.argmax(1), k)
        record = {
            "epoch": epoch,
            "train_loss": total / max(seen, 1),
            "val_macro_f1": val_f1,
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
    outputs = {
        name: predict(model, b, size, amp)
        for name, b in (("train", train_b), ("val", val_b), ("test", test_b), ("novel", novel_b))
    }
    np.savez_compressed(
        out / "logits.npz",
        val_logits=outputs["val"][0],
        val_y=y[fold.val],
        val_index=fold.val,
        test_logits=outputs["test"][0],
        test_y=y[fold.test],
        test_index=fold.test,
        novel_logits=outputs["novel"][0],
        novel_label=arrays.label[fold.novel],
        novel_index=fold.novel,
    )
    feature_arrays: dict[str, Any] = {
        f"{name}_features": o[1].astype(np.float16) for name, o in outputs.items()
    }
    feature_arrays.update(train_y=y[train_index], train_index=train_index)
    np.savez_compressed(out / "features.npz", **feature_arrays)
    y_test = y[fold.test]
    report = classification_report(
        y_test, torch.softmax(torch.from_numpy(outputs["test"][0]), 1).numpy(), CLASS_NAMES
    )
    report["best_val_macro_f1"] = best_f1
    report["n_train"] = len(train_index)

    shift: dict[str, Any] = {"test_y": y_test}
    report["shift_macro_f1"] = {}
    test_images = arrays.x[fold.test]
    for name in CORRUPTIONS:
        for s in SEVERITIES:
            images = corrupt(test_images, name, s, seed=0)
            batcher = DeviceBatcher(images, y_test, np.arange(len(images)), 2 * bs, device)
            logits, _ = predict(model, batcher, size, amp)
            shift[f"{name}_s{s}"] = logits
            report["shift_macro_f1"][f"{name}_s{s}"] = macro_f1(y_test, logits.argmax(1), k)
    np.savez_compressed(out / "shift_logits.npz", **shift)
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    (out / "done.json").write_text(json.dumps({"epochs_run": len(history)}))
    log.info("test macro-F1 %.4f -> %s", report["macro_f1"], out)
    return out
