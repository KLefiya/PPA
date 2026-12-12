"""Classical SEM pipeline on synthetic SEM-like images."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from reliable_adc.sem.classical import FEATURE_NAMES, dice_iou, extract, segment
from sem_fakes import write_fake_carinthia


def sem_like(rng: np.random.Generator, bright: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Noisy field with a brightness gradient (charging) and one centred elliptical defect."""
    xx = np.mgrid[:128, :128][1]
    image = 60 + 0.3 * xx + rng.normal(0, 10, (128, 128))
    mask = np.zeros((128, 128), np.uint8)
    cv2.ellipse(mask, (64, 62), (14, 8), 20, 0, 360, 1, -1)
    image[mask > 0] += 70 if bright else -45
    return image.clip(0, 255).astype(np.uint8), mask


@pytest.mark.parametrize("bright", [True, False])
def test_segment_finds_bright_and_dark_defects_despite_gradient(bright):
    image, mask = sem_like(np.random.default_rng(0), bright)
    dice, _ = dice_iou(segment(image), mask)
    assert dice > 0.8


def test_segment_prefers_the_central_component():
    image, mask = sem_like(np.random.default_rng(1))
    cv2.circle(image, (12, 12), 6, 250, -1)  # off-centre artefact
    pred = segment(image)
    assert pred[12, 12] == 0 and dice_iou(pred, mask)[0] > 0.8


def test_features_have_fixed_length_even_without_a_region():
    flat = np.full((64, 64), 90, np.uint8)
    feats, mask = extract(flat)
    assert mask.sum() == 0
    assert feats.shape == (len(FEATURE_NAMES),) and np.isfinite(feats).all()
    assert feats[FEATURE_NAMES.index("found")] == 0


def test_dice_iou_edge_cases():
    a = np.zeros((4, 4), np.uint8)
    assert dice_iou(a, a) == (1.0, 1.0)
    b = a.copy()
    b[:2] = 1
    assert dice_iou(b, a) == (0.0, 0.0)
    assert dice_iou(b, b) == (1.0, 1.0)


def test_run_sem_classical_end_to_end(tmp_path):
    def load(name: str, path: str):
        spec = importlib.util.spec_from_file_location(name, Path(path))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    data = write_fake_carinthia(tmp_path / "raw")
    processed = tmp_path / "processed"
    load("prep", "scripts/prepare_carinthia.py").main(
        ["--data", str(data), "--out", str(processed), "--size", "64", "--n-folds", "3"]
    )
    out = tmp_path / "runs"
    load("cls", "scripts/run_sem_classical.py").main(
        [
            "--data", str(processed / "carinthia_64.npz"),
            "--folds", str(processed / "carinthia_folds.npz"),
            "--out", str(out),
        ]
    )  # fmt: skip
    res = json.loads((out / "results.json").read_text())
    assert len(res["folds"]) == 3
    assert 0 <= res["summary"]["macro_f1"]["mean"] <= 1
    assert "segmentation" in res["summary"]
    z = np.load(out / "fold0" / "logits.npz")
    assert z["test_logits"].shape == (len(z["test_y"]), 4)
    assert set(z["novel_label"]) == {2, 5}


def test_feature_cache_is_invalidated_when_images_change(tmp_path):
    spec = importlib.util.spec_from_file_location("cls2", Path("scripts/run_sem_classical.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rng = np.random.default_rng(0)
    x = rng.integers(0, 255, (3, 32, 32)).astype(np.uint8)
    names = np.array(["a", "b", "c"])
    cache = tmp_path / "cache.npz"
    cfg = mod.PRESETS["nlm"]
    first, _ = mod.features_cached(x, names, cache, 1, cfg)
    reordered, _ = mod.features_cached(x[::-1].copy(), names[::-1].copy(), cache, 1, cfg)
    np.testing.assert_allclose(reordered, first[::-1])
    again, _ = mod.features_cached(x[::-1].copy(), names[::-1].copy(), cache, 1, cfg)
    np.testing.assert_array_equal(again, reordered)
    # other pipeline settings must not reuse the cache
    fast = mod.PRESETS["median"]
    assert mod.images_identity(x, names, fast) != mod.images_identity(x, names, cfg)


def test_presets_are_valid_and_differ():
    from reliable_adc.sem.classical import PRESETS, ClassicalConfig, segment

    assert PRESETS["nlm"] == ClassicalConfig()
    assert len(set(PRESETS.values())) == len(PRESETS)
    image = np.random.default_rng(0).integers(0, 255, (64, 64)).astype(np.uint8)
    for cfg in PRESETS.values():
        assert segment(image, cfg).shape == image.shape
    with pytest.raises(ValueError):
        segment(image, ClassicalConfig(denoiser="gaussian"))


def test_speed_sweep_reports_every_preset(tmp_path):
    from reliable_adc.sem.classical import PRESETS
    from sem_fakes import fake_sem

    spec = importlib.util.spec_from_file_location("speed", Path("scripts/classical_speed_sweep.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rng = np.random.default_rng(0)
    pairs = [fake_sem(label, rng, size=96) for label in (1, 3, 4, 6, 3)]
    x = np.stack([p[0] for p in pairs])
    masks = np.stack([p[1] for p in pairs]).astype(np.uint8)
    res = mod.sweep(x, masks, n_time=3, n_jobs=1)
    assert set(res) == set(PRESETS)
    assert res["nlm"]["iou_vs_nlm"] == 1.0 and res["nlm"]["speedup_vs_nlm"] == 1.0
    for r in res.values():
        assert r["ms_per_image"] > 0 and 0 <= r["dice_defect_images"] <= 1
