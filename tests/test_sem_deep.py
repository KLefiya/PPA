"""SEM deep models, augmentation, corruptions, training loop and few-shot probes."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from reliable_adc.config import load_config  # noqa: E402
from reliable_adc.sem.augment import augment, to_input  # noqa: E402
from reliable_adc.sem.corruptions import CORRUPTIONS, corrupt  # noqa: E402
from reliable_adc.sem.fewshot import fewshot_curve, sample_shots  # noqa: E402
from reliable_adc.sem.models import build_sem_model, param_groups  # noqa: E402
from sem_fakes import write_fake_carinthia  # noqa: E402

pytestmark = pytest.mark.torch
ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    root = tmp_path_factory.mktemp("sem")
    data = write_fake_carinthia(root / "raw")
    out = root / "processed"
    _load("prep", "scripts/prepare_carinthia.py").main(
        ["--data", str(data), "--out", str(out), "--size", "32", "--n-folds", "3"]
    )
    return out


@pytest.mark.parametrize("arch,size", [("resnet18", 32), ("dinov2_vits14", 28)])
def test_models_give_logits_and_features(arch, size):
    model = build_sem_model({"arch": arch, "pretrained": False}, 4, size)
    x = to_input(torch.randint(0, 256, (2, 32, 32), dtype=torch.uint8), size)
    assert model(x).shape == (2, 4)
    assert model.features(x).shape == (2, model.n_features)
    groups = param_groups(model, 1e-3, 0.1)
    assert groups[0]["lr"] == pytest.approx(1e-4) and groups[1]["lr"] == pytest.approx(1e-3)


def test_to_input_normalises_and_replicates_channels():
    x = torch.full((1, 16, 16), 128, dtype=torch.uint8)
    out = to_input(x, 8)
    assert out.shape == (1, 3, 8, 8)
    assert not torch.allclose(out[0, 0], out[0, 1])  # per-channel ImageNet statistics


def test_augment_keeps_dtype_shape_and_is_seeded():
    x = torch.randint(0, 256, (4, 16, 16), dtype=torch.uint8)
    a = augment(x, torch.Generator().manual_seed(0))
    b = augment(x, torch.Generator().manual_seed(0))
    assert a.dtype == torch.uint8 and a.shape == x.shape
    assert torch.equal(a, b) and not torch.equal(a, x)


@pytest.mark.parametrize("name", list(CORRUPTIONS))
def test_corruptions_are_deterministic_and_grow_with_severity(name):
    rng = np.random.default_rng(0)
    images = rng.integers(40, 200, (3, 32, 32)).astype(np.uint8)
    images[:, 10:20, 10:20] = 230
    d = [np.abs(corrupt(images, name, s).astype(float) - images).mean() for s in (1, 2, 3)]
    assert d[0] < d[1] < d[2]
    np.testing.assert_array_equal(corrupt(images, name, 2), corrupt(images, name, 2))
    with pytest.raises(ValueError):
        corrupt(images, name, 4)


def test_sample_shots():
    y = np.array([0] * 10 + [1] * 3)
    idx = sample_shots(np.arange(13), y, 5, np.random.default_rng(0))
    assert (y[idx] == 0).sum() == 5 and (y[idx] == 1).sum() == 3
    assert len(sample_shots(np.arange(13), y, None, np.random.default_rng(0))) == 13


def test_fewshot_curve_on_separable_features():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(3), 40)
    feats = np.eye(3)[y] * 5 + rng.normal(0, 0.3, (120, 3))
    train, test = np.arange(0, 120, 2), np.arange(1, 120, 2)
    res = fewshot_curve(feats, y, train, test, [1, 5, None], repeats=3, n_classes=3)
    assert res["linear"]["5"]["mean"] > 0.95 and res["knn"]["all"]["n"] == 1


def _cfg(prepared: Path, out: Path, *extra: str):
    return load_config(
        ROOT / "configs" / "sem" / "base.yaml",
        [
            f"data.path={prepared / 'carinthia_32.npz'}",
            f"data.folds={prepared / 'carinthia_folds.npz'}",
            f"output.root={out}",
            "model.arch=resnet18",
            "model.pretrained=false",
            "model.image_size=32",
            "train.epochs=2",
            "train.batch_size=16",
            "train.device=cpu",
            *extra,
        ],
    )


def test_train_sem_end_to_end_and_resume(prepared, tmp_path):
    from reliable_adc.sem.train import train_sem

    run = train_sem(_cfg(prepared, tmp_path))
    for f in ("logits.npz", "features.npz", "shift_logits.npz", "metrics.json", "done.json"):
        assert (run / f).exists(), f
    z = np.load(run / "logits.npz")
    assert z["test_logits"].shape == (len(z["test_y"]), 4)
    assert set(z["novel_label"]) == {2, 5}
    feats = np.load(run / "features.npz")
    assert feats["novel_features"].shape[0] == len(z["novel_label"])
    metrics = json.loads((run / "metrics.json").read_text())
    assert set(metrics["shift_macro_f1"]) == {f"{c}_s{s}" for c in CORRUPTIONS for s in (1, 2, 3)}
    mtime = (run / "metrics.json").stat().st_mtime
    assert train_sem(_cfg(prepared, tmp_path)) == run
    assert (run / "metrics.json").stat().st_mtime == mtime, "finished run is skipped"


def test_train_sem_few_shots(prepared, tmp_path):
    from reliable_adc.sem.train import train_sem

    run = train_sem(_cfg(prepared, tmp_path, "split.shots_per_class=2", "train.epochs=1"))
    assert json.loads((run / "metrics.json").read_text())["n_train"] <= 8


def test_extract_and_fewshot_scripts(prepared, tmp_path):
    feat_dir = tmp_path / "features"
    _load("ext", "scripts/extract_sem_features.py").main(
        [
            "--data", str(prepared / "carinthia_32.npz"), "--arch", "resnet18",
            "--out", str(feat_dir), "--image-size", "32", "--no-pretrained", "--device", "cpu",
        ]
    )  # fmt: skip
    out = tmp_path / "fewshot"
    _load("fs", "scripts/run_fewshot.py").main(
        [
            "--data", str(prepared / "carinthia_32.npz"),
            "--folds", str(prepared / "carinthia_folds.npz"),
            "--features", str(feat_dir / "resnet18.npz"),
            "--out", str(out), "--shots", "1", "2", "--repeats", "2",
        ]
    )  # fmt: skip
    res = json.loads((out / "results.json").read_text())
    assert set(res["resnet18"]["summary"]["linear"]) == {"1", "2", "all"}


def test_sem_manifest_lines_are_valid_and_unique():
    from reliable_adc.sem.models import ARCHS
    from reliable_adc.sem.train import run_name

    manifest = ROOT / "jobs" / "myriad" / "manifests" / "a1_sem.txt"
    lines = [
        ln for ln in manifest.read_text().splitlines() if ln.strip() and not ln.startswith("#")
    ]
    names = []
    for line in lines:
        cfg = load_config(ROOT / "configs" / "sem" / "base.yaml", line.split())
        assert cfg["model"]["arch"] in ARCHS
        assert 0 <= cfg["split"]["fold"] < 5
        names.append(run_name(cfg))
    assert len(names) == len(set(names)), "two lines would write the same run directory"
