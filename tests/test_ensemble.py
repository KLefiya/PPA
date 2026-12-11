import importlib.util
from pathlib import Path

import numpy as np
import pytest
import yaml

from reliable_adc.uncertainty.calibration import softmax
from reliable_adc.uncertainty.ensemble import mean_proba_logits, member_disagreement, split_seed

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_mean_proba_logits_averages_softmax():
    rng = np.random.default_rng(0)
    members = [rng.normal(0, 3, (50, 9)) for _ in range(4)]
    expected = np.mean([softmax(m) for m in members], axis=0)
    got = softmax(mean_proba_logits(members))
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-12)
    # one member is the identity, up to a constant shift of the logits
    np.testing.assert_allclose(softmax(mean_proba_logits(members[:1])), softmax(members[0]))
    with pytest.raises(ValueError):
        mean_proba_logits([])


def test_member_disagreement():
    a = np.array([[5.0, 0.0], [0.0, 5.0]])
    b = np.array([[5.0, 0.0], [5.0, 0.0]])
    c = np.array([[5.0, 0.0], [5.0, 0.0]])
    # sample 0: all agree; sample 1: the ensemble picks class 0, member a disagrees
    np.testing.assert_allclose(member_disagreement([a, b, c]), [0.0, 1 / 3])


def test_split_seed():
    assert split_seed("official_f0_ce_s3") == ("official_f0_ce", 3)
    assert split_seed("lot_f0_weighted_ce_s12") == ("lot_f0_weighted_ce", 12)
    assert split_seed("official_f0_ce_ens5") is None


def _run(root: Path, name: str, seed: int, *, test_index=None, done=True) -> None:
    rng = np.random.default_rng(seed)
    run = root / name
    run.mkdir(parents=True)
    np.savez_compressed(
        run / "logits.npz",
        val_logits=rng.normal(size=(30, 9)),
        val_y=np.arange(30) % 9,
        val_index=np.arange(30),
        test_logits=rng.normal(size=(40, 9)),
        test_y=np.arange(40) % 9,
        test_index=np.arange(100, 140) if test_index is None else test_index,
    )
    cfg = {"seed": seed, "split": {"scheme": "official", "fold": 0}, "output": {"name": None}}
    (run / "config.yaml").write_text(yaml.safe_dump(cfg))
    if done:
        (run / "done.json").write_text("{}")


def test_build_ensembles_groups_by_seed(tmp_path: Path):
    for s in range(3):
        _run(tmp_path, f"official_f0_ce_s{s}", s)
    _run(tmp_path, "official_f0_ce_s3", 3, done=False)  # unfinished: left out
    _run(tmp_path, "lot_f0_ce_s0", 7)  # a single seed: no ensemble
    written = _script("ensemble_runs").build_ensembles(tmp_path)
    assert [p.name for p in written] == ["official_f0_ce_ens3"]
    ens = tmp_path / "official_f0_ce_ens3"
    z = np.load(ens / "logits.npz")
    members = [np.load(tmp_path / f"official_f0_ce_s{s}" / "logits.npz") for s in range(3)]
    np.testing.assert_allclose(
        softmax(z["test_logits"]),
        np.mean([softmax(m["test_logits"]) for m in members], axis=0),
        rtol=1e-5,
    )
    np.testing.assert_array_equal(z["test_index"], members[0]["test_index"])
    assert z["test_disagreement"].shape == (40,)
    cfg = yaml.safe_load((ens / "config.yaml").read_text())
    assert cfg["ensemble"]["members"] == [f"official_f0_ce_s{s}" for s in range(3)]
    assert cfg["seed"] == 0 and (ens / "done.json").exists()
    # running again rewrites the same ensemble instead of nesting one
    assert [p.name for p in _script("ensemble_runs").build_ensembles(tmp_path)] == [
        "official_f0_ce_ens3"
    ]


def test_build_ensembles_rejects_mismatched_splits(tmp_path: Path):
    _run(tmp_path, "official_f0_ce_s0", 0)
    _run(tmp_path, "official_f0_ce_s1", 1, test_index=np.arange(200, 240))
    with pytest.raises(ValueError, match="test_index"):
        _script("ensemble_runs").build_ensembles(tmp_path)
