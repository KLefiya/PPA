import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from conftest import make_fake_lswmd  # noqa: E402
from reliable_adc.config import load_config  # noqa: E402
from reliable_adc.models import build_model  # noqa: E402
from reliable_adc.training.data import DeviceBatcher, one_hot, random_dihedral  # noqa: E402
from reliable_adc.training.losses import build_loss, class_weights  # noqa: E402
from reliable_adc.training.train import _restore_scaler, train  # noqa: E402

pytestmark = pytest.mark.torch
ROOT = Path(__file__).resolve().parents[1]


def test_one_hot_channels():
    maps = torch.tensor([[[0, 1], [2, 2]]], dtype=torch.uint8)
    x = one_hot(maps)
    assert x.shape == (1, 3, 2, 2)
    assert torch.equal(x.sum(1), torch.ones(1, 2, 2))
    assert x[0, 2].tolist() == [[0, 0], [1, 1]]


def test_dihedral_outputs_are_group_elements_and_keep_radius():
    g = torch.Generator().manual_seed(0)
    maps = torch.randint(0, 3, (64, 9, 9), generator=g, dtype=torch.uint8)
    out = random_dihedral(maps, g)
    yy, xx = torch.meshgrid(torch.arange(9), torch.arange(9), indexing="ij")
    radius = (yy - 4) ** 2 + (xx - 4) ** 2
    for m, o in zip(maps, out, strict=True):
        candidates = [torch.rot90(m, r, (0, 1)) for r in range(4)]
        candidates += [torch.flip(c, (1,)) for c in candidates]
        assert any(torch.equal(o, c) for c in candidates)
        # the multiset of radii of failing dies is unchanged
        assert sorted(radius[m == 2].tolist()) == sorted(radius[o == 2].tolist())


def test_batcher_covers_split_once():
    x = np.arange(10 * 4, dtype=np.uint8).reshape(10, 2, 2) % 3
    y = np.arange(10)
    b = DeviceBatcher(x, y, np.array([1, 3, 5, 7, 9]), batch_size=2, device=torch.device("cpu"))
    assert b.n_batches() == 3
    seen = torch.cat([yb for _, yb in b.batches(shuffle=True)])
    assert sorted(seen.tolist()) == [1, 3, 5, 7, 9]


def test_class_weights_mean_one_over_present_classes():
    w = class_weights(torch.tensor([100, 25, 0, 4]), power=0.5)
    assert w[2] == 0
    assert w[[0, 1, 3]].mean().item() == pytest.approx(1.0)
    assert w[3] > w[1] > w[0]


def test_focal_with_gamma_zero_is_ce_and_uniform_adjustment_is_ce():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(16, 4, generator=g)
    target = torch.randint(0, 4, (16,), generator=g)
    counts = torch.tensor([10, 10, 10, 10])
    ce = torch.nn.functional.cross_entropy(logits, target)
    focal = build_loss({"name": "focal", "gamma": 0.0}, counts)
    la = build_loss({"name": "logit_adjusted", "tau": 1.0}, counts)
    assert focal(logits, target).item() == pytest.approx(ce.item(), rel=1e-5)
    assert la(logits, target).item() == pytest.approx(ce.item(), rel=1e-5)
    with pytest.raises(ValueError, match="unknown loss"):
        build_loss({"name": "dice"}, counts)


@pytest.mark.parametrize("size", [32, 64])
def test_model_shapes(size):
    model = build_model({"arch": "resnet18", "dropout": 0.1}, n_classes=9)
    x = torch.zeros(2, 3, size, size)
    assert model(x).shape == (2, 9)
    assert model.features(x).shape == (2, 512)


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_train_end_to_end_with_resume(tmp_path: Path, monkeypatch):
    raw = tmp_path / "LSWMD.pkl"
    make_fake_lswmd(n_lots=30, wafers_per_lot=8).to_pickle(raw)
    _script("prepare_wm811k").main(
        ["--raw", str(raw), "--out", str(tmp_path), "--size", "16", "--strategies", "pad"]
    )
    data = tmp_path / "wm811k_pad16.npz"
    _script("make_splits").main(
        [
            "--data",
            str(data),
            "--out",
            str(tmp_path / "splits"),
            "--folds",
            "3",
            "--val-frac",
            "0.25",
            "--schemes",
            "lot",
        ]
    )
    overrides = [
        f"data.path={data}",
        f"data.splits_dir={tmp_path / 'splits'}",
        f"output.root={tmp_path / 'runs'}",
        "train.batch_size=32",
        "train.device=cpu",
        "train.epochs=1",
        "loss.name=weighted_ce",
        "loss.power=0.5",
    ]
    cfg = load_config(ROOT / "configs" / "cnn" / "base.yaml", overrides)
    out = train(cfg)
    assert out.name == "lot_f0_weighted_ce_s0"
    for name in ("config.yaml", "best.pt", "last.pt", "logits.npz", "metrics.json", "done.json"):
        assert (out / name).exists()

    # a finished run is skipped; an unfinished one resumes from last.pt
    assert train(cfg) == out
    (out / "done.json").unlink()
    # Checkpoints must be read onto the CPU: a GPU-mapped generator state makes
    # torch.Generator.set_state fail, which CPU-only CI cannot otherwise see.
    load_devices = []
    real_load = torch.load

    def spy_load(*args, **kwargs):
        load_devices.append(kwargs.get("map_location"))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", spy_load)
    train(load_config(ROOT / "configs" / "cnn" / "base.yaml", [*overrides, "train.epochs=2"]))
    assert load_devices[0] == "cpu"
    history = (out / "history.jsonl").read_text().splitlines()
    assert [json.loads(h)["epoch"] for h in history] == [0, 1]

    logits = np.load(out / "logits.npz")
    assert logits["test_logits"].shape == (len(logits["test_y"]), 9)
    metrics = json.loads((out / "metrics.json").read_text())
    assert 0 <= metrics["macro_f1"] <= 1

    summary = _script("summarise_cnn")
    summary.main([str(tmp_path / "runs")])

    group_file = tmp_path / "components.npz"
    with np.load(data) as d:
        _, components = np.unique(d["lot"], return_inverse=True)
    reserved_cfg = load_config(
        ROOT / "configs" / "cnn" / "base.yaml",
        [*overrides, "split.reserve_calibration=true", f"data.component_path={group_file}"],
    )
    np.savez(group_file, components=components, fingerprint="wrong")
    with pytest.raises(ValueError, match="component rows"):
        train(reserved_cfg)
    np.savez(group_file, components=components, fingerprint=logits["fingerprint"])
    reserved = train(reserved_cfg)
    assert reserved != out
    with np.load(reserved / "logits.npz") as z, np.load(data) as d:
        parts = [z[f"{k}_index"] for k in ("train", "val", "cal", "test")]
        np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(len(d["lot"])))
        for i, a in enumerate(parts):
            for b in parts[:i]:
                assert not np.intersect1d(d["lot"][a], d["lot"][b]).size
        assert z["cal_logits"].shape == (len(z["cal_index"]), 9)
        np.testing.assert_array_equal(z["cal_y"], d["y"][z["cal_index"]])


def test_summary_separates_resize_variants(tmp_path: Path, capsys):
    for name, data in (("a", "wm811k_pad64.npz"), ("b", "wm811k_stretch64.npz")):
        run = tmp_path / name
        run.mkdir()
        (run / "config.yaml").write_text(
            f"data: {{path: data/processed/{data}}}\nmodel: {{arch: resnet18}}\n"
            "loss: {name: ce}\nsplit: {scheme: lot, fold: 0}\n"
        )
        metrics = {"macro_f1": 0.5, "balanced_accuracy": 0.5, "accuracy": 0.9, "ece": 0.1, "nll": 1}
        (run / "metrics.json").write_text(json.dumps(metrics))
    _script("summarise_cnn").main([str(tmp_path)])
    out = capsys.readouterr().out
    assert "resnet18 / ce / wm811k_pad64" in out
    assert "resnet18 / ce / wm811k_stretch64" in out


@pytest.mark.parametrize("native", [True, False])
def test_bf16_check_excludes_emulation(monkeypatch, native):
    from reliable_adc.training import train as train_mod

    def fake_is_bf16_supported(including_emulation=True):
        return native or including_emulation  # V100: True only with emulation

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", fake_is_bf16_supported)
    assert train_mod.native_bf16_supported() is native


@pytest.mark.parametrize(("native", "expected"), [(True, "bfloat16"), (False, "float16")])
def test_autocast_dtype_follows_native_bf16(monkeypatch, native, expected):
    from reliable_adc.training import train as train_mod

    monkeypatch.setattr(train_mod, "native_bf16_supported", lambda: native)
    _, dtype = train_mod._autocast(torch.device("cuda"), enabled=True)
    assert dtype == getattr(torch, expected)


def test_autocast_off_on_cpu():
    from reliable_adc.training import train as train_mod

    _, dtype = train_mod._autocast(torch.device("cpu"), enabled=True)
    assert dtype is None


class _RecordingScaler:
    def __init__(self, enabled: bool) -> None:
        self.enabled, self.loaded = enabled, []

    def is_enabled(self) -> bool:
        return self.enabled

    def load_state_dict(self, state: dict) -> None:
        if not state and self.enabled:
            raise RuntimeError("The source state dict is empty")
        self.loaded.append(state)


@pytest.mark.parametrize("enabled", [True, False])
def test_restore_scaler_skips_empty_state_from_bf16_checkpoint(enabled):
    # a bf16 run saves an empty scaler state; resuming it in fp16 must not crash
    scaler = _RecordingScaler(enabled)
    _restore_scaler(scaler, {})  # type: ignore[arg-type]
    assert scaler.loaded == []


def test_restore_scaler_loads_saved_state():
    scaler = _RecordingScaler(enabled=True)
    _restore_scaler(scaler, {"scale": 1024.0})  # type: ignore[arg-type]
    assert scaler.loaded == [{"scale": 1024.0}]
