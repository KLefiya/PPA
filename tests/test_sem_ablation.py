"""Ablation tooling: prepare flags, the dHash radius sweep, the comparison script, the manifest."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

from reliable_adc.config import load_config
from sem_fakes import write_fake_carinthia

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_prepare_ablation_flags(tmp_path):
    data = write_fake_carinthia(tmp_path / "raw")
    prep = _script("prepare_carinthia")
    base = ["--data", str(data), "--size", "64", "--n-folds", "3"]
    prep.main([*base, "--out", str(tmp_path / "main")])
    prep.main([*base, "--out", str(tmp_path / "nocrop"), "--crop", "0"])
    prep.main([*base, "--out", str(tmp_path / "random"), "--split", "random"])
    rep = {
        d: json.loads((tmp_path / d / "carinthia_report.json").read_text())
        for d in ("main", "nocrop", "random")
    }
    assert rep["main"]["crop_px"] == 4 and rep["nocrop"]["crop_px"] == 0
    assert rep["random"]["split"] == "random" and rep["main"]["split"] == "grouped"
    # same images in the same order, so runs on any cache can be compared image by image
    assert (
        rep["nocrop"]["fingerprint"] == rep["main"]["fingerprint"] == rep["random"]["fingerprint"]
    )
    raw = np.load(tmp_path / "nocrop" / "carinthia_64.npz")["x"]
    cropped = np.load(tmp_path / "main" / "carinthia_64.npz")["x"]
    assert raw.shape == cropped.shape and not np.array_equal(raw, cropped)
    assert rep["nocrop"]["border_audit"]["auc_class6_vs_rest_raw"] > 0.95
    # the crop ablation keeps the main groups and folds, so only the crop differs
    main_c = np.load(tmp_path / "main" / "carinthia_64.npz")
    nocrop_c = np.load(tmp_path / "nocrop" / "carinthia_64.npz")
    assert np.array_equal(main_c["group"], nocrop_c["group"])
    assert np.array_equal(main_c["dhash"], nocrop_c["dhash"])
    fm, fn = (np.load(tmp_path / d / "carinthia_folds.npz") for d in ("main", "nocrop"))
    assert all(np.array_equal(fm[k], fn[k]) for k in fm.files)
    # and the sweep at the prepare radius reproduces the stored groups
    rows = _script("dup_radius_sweep").sweep(main_c["dhash"], main_c["label"], [8])
    assert rows[0]["largest_group"] == np.bincount(main_c["group"]).max()


def test_radius_sweep_reports_monotone_groups():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (5, 32, 32)).astype(np.uint8)
    images = np.concatenate(
        [base, (base.astype(int) + rng.integers(-3, 4, base.shape)).clip(0, 255).astype(np.uint8)]
    )
    labels = np.r_[np.arange(5), np.arange(5)]
    from reliable_adc.sem.near_duplicates import dhash

    bits = np.stack([dhash(im, 16) for im in images])
    rows = _script("dup_radius_sweep").sweep(bits, labels, [0, 8, 256])
    assert [r["largest_group"] for r in rows] == sorted(r["largest_group"] for r in rows)
    assert rows[-1]["largest_group"] == 10 and rows[-1]["mixed_label_groups"] == 1
    assert rows[1]["mixed_label_groups"] == 0


def _fake_run(path: Path, y: np.ndarray, idx: np.ndarray, train: np.ndarray, acc: float, seed: int):
    rng = np.random.default_rng(seed)
    pred = np.where(rng.random(len(y)) < acc, y, (y + 1) % 4)
    path.mkdir(parents=True)
    np.savez(path / "logits.npz", test_logits=np.eye(4)[pred], test_y=y, test_index=idx)
    np.savez(path / "features.npz", train_index=train)


def test_ablation_script_pairs_conditions_and_finds_twins(tmp_path):
    n = 400
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, n)
    groups = np.arange(n) // 2  # every image has one twin
    names = np.array([f"i{i}" for i in range(n)])
    data = tmp_path / "c.npz"
    np.savez(
        data,
        x=np.zeros((n, 2, 2), np.uint8),
        label=np.array([1, 3, 4, 6])[y],
        name=names,
        group=groups,
    )
    halves = [np.arange(0, n, 2), np.arange(1, n, 2)]  # twins split across train and test
    for k in range(2):
        test, train = halves[k], halves[1 - k]
        _fake_run(tmp_path / f"main/f{k}", y[test], test, train, 0.95, k)
        _fake_run(tmp_path / f"worse/f{k}", y[test], test, train, 0.80, 10 + k)
    out = tmp_path / "out"
    _script("analyse_sem_ablation").main(
        ["--data", str(data), "--out", str(out), "--n-boot", "200",
         f"main={tmp_path}/main/f*", f"worse={tmp_path}/worse/f*"]
    )  # fmt: skip
    res = json.loads((out / "ablation.json").read_text())
    d = res["worse"]["paired_diff_vs_ref"]["macro_f1"]
    assert d["hi"] < 0 and d["lo"] < d["value"] < d["hi"]
    assert res["main"]["twins"]["share_with_twin"] == 1.0
    lo, hi = res["main"]["ci"]["macro_f1"]["lo"], res["main"]["ci"]["macro_f1"]["hi"]
    assert lo <= res["main"]["ci"]["macro_f1"]["value"] <= hi
    assert "worse" in (out / "ablation.md").read_text()


def test_group_bootstrap_widens_intervals_for_duplicated_images():
    boot = _script("analyse_sem_ablation").bootstrap
    rng = np.random.default_rng(0)
    y = rng.integers(0, 6, 40)
    pred = np.where(rng.random(40) < 0.7, y, (y + 1) % 6)
    # every image re-imaged 10 times: 400 rows, 40 independent sites
    yy, pp, groups = np.repeat(y, 10), np.repeat(pred, 10), np.repeat(np.arange(40), 10)
    iid = boot(yy, pp, n=300)["accuracy"]
    grouped = boot(yy, pp, n=300, groups=groups)["accuracy"]
    assert iid["value"] == grouped["value"]
    assert grouped["hi"] - grouped["lo"] > 2 * (iid["hi"] - iid["lo"])
    # paired difference of identical predictions stays exactly zero
    same = boot(yy, pp, pp, n=50, groups=groups)["accuracy"]
    assert same["lo"] == same["hi"] == 0.0


def test_ablation_manifest_lines_are_valid_and_unique():
    from reliable_adc.sem.train import run_name

    lines = [
        ln.split()
        for ln in (ROOT / "jobs/myriad/manifests/a2_ablation.txt").read_text().splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    assert len(lines) == 20
    dirs = set()
    for ov in lines:
        cfg = load_config(ROOT / "configs/sem/base.yaml", ov)
        assert cfg["output"]["root"].startswith("runs/sem_ablation_runs/")
        dirs.add((cfg["output"]["root"], run_name(cfg)))
    assert len(dirs) == len(lines)
