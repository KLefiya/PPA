"""U-Net shapes, loss behaviour and an end-to-end CPU run on fake Carinthia-S."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from reliable_adc.config import load_config  # noqa: E402
from reliable_adc.sem.seg_train import joint_dihedral  # noqa: E402
from reliable_adc.sem.unet import UNet, dice_bce_loss  # noqa: E402
from sem_fakes import write_fake_carinthia  # noqa: E402

pytestmark = pytest.mark.torch
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("size", [32, 48, 64])
def test_unet_output_matches_input_size(size):
    model = UNet(pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.zeros(2, 3, size, size))
    assert out.shape == (2, 1, size, size)


def test_loss_prefers_the_right_mask_and_handles_empty_targets():
    target = torch.zeros(2, 16, 16)
    target[0, 4:8, 4:8] = 1
    good = torch.where(target > 0, 8.0, -8.0)
    bad = -good
    assert dice_bce_loss(good, target) < dice_bce_loss(bad, target)
    empty = torch.zeros(1, 16, 16)
    assert torch.isfinite(dice_bce_loss(torch.full((1, 16, 16), -8.0), empty))


def test_joint_dihedral_moves_image_and_mask_together():
    x = torch.zeros(1, 8, 8, dtype=torch.uint8)
    x[0, 0, 1] = 255
    m = (x > 0).float()
    for seed in range(8):
        xa, ma = joint_dihedral(x, m, torch.Generator().manual_seed(seed))
        assert torch.equal((xa > 0).float(), ma)


def test_train_unet_end_to_end(tmp_path):
    spec = importlib.util.spec_from_file_location("prep", ROOT / "scripts/prepare_carinthia.py")
    assert spec and spec.loader
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)
    data = write_fake_carinthia(tmp_path / "raw")
    processed = tmp_path / "processed"
    prep.main(["--data", str(data), "--out", str(processed), "--size", "32", "--n-folds", "3"])

    from reliable_adc.sem.seg_train import train_unet

    cfg = load_config(
        ROOT / "configs" / "sem" / "unet.yaml",
        [
            f"data.path={processed / 'carinthia_32.npz'}",
            f"data.folds={processed / 'carinthia_folds.npz'}",
            f"output.root={tmp_path / 'runs'}",
            "model.pretrained=false",
            "train.epochs=2",
            "train.batch_size=8",
            "train.device=cpu",
        ],
    )
    run = train_unet(cfg)
    metrics = json.loads((run / "metrics.json").read_text())
    assert 0 <= metrics["dice_mean_defect_images"] <= 1
    assert "6" not in metrics["dice_by_label"]  # class 6 has empty masks
    assert metrics["empty_prediction_rate_on_empty_masks"] is not None
    z = np.load(run / "pred_masks.npz")
    assert z["masks"].shape[0] == len(z["index"]) and z["masks"].dtype == np.uint8
    assert train_unet(cfg) == run  # finished run is skipped
