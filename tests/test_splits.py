import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from conftest import make_fake_lswmd
from reliable_adc.splits import (
    Split,
    check_split,
    fingerprint,
    load_splits,
    make_splits,
    official_split,
    reserve_calibration,
    save_splits,
)

N_LOTS, PER_LOT, N_CLASSES = 60, 20, 4


def test_reserved_lots_keep_linked_groups_and_fail_closed():
    lots = np.repeat(np.arange(8), 2)
    components = np.repeat(np.array([0, 1, 2, 2, 3, 4, 5, 6]), 2)
    s = Split("lot", 0, np.arange(4), np.arange(4, 12), np.arange(12, 16))
    dev, cal = reserve_calibration(s, lots, components=components)
    assert not np.intersect1d(components[dev], components[cal]).size
    np.testing.assert_array_equal(np.sort(np.r_[dev, cal]), s.val)
    components[0] = 2
    with pytest.raises(ValueError, match="one lot"):
        reserve_calibration(s, lots, components=components)
    components[1] = 2
    with pytest.raises(ValueError, match="lots shared"):
        reserve_calibration(s, lots, components=components)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    lots = np.repeat([f"lot{i}" for i in range(N_LOTS)], PER_LOT)
    # lot-level effect: each lot has a dominant class, as real lots share a process state
    dominant = rng.integers(0, N_CLASSES, N_LOTS)
    noise = rng.integers(0, N_CLASSES, len(lots))
    y = np.where(rng.random(len(lots)) < 0.7, np.repeat(dominant, PER_LOT), noise)
    official = np.where(np.arange(N_LOTS) % 3 == 0, "test", "train")
    return y.astype(np.int64), lots, np.repeat(official, PER_LOT)


@pytest.mark.parametrize("scheme", ["random", "lot", "official"])
def test_parts_partition_the_rows(data, scheme):
    y, lots, official = data
    splits = make_splits(scheme, y, lots, official, n_folds=5, val_frac=0.1, seed=0)
    assert len(splits) == (1 if scheme == "official" else 5)
    for s in splits:
        check_split(s, len(y), None if scheme == "random" else lots)
        covered = np.concatenate([s.train, s.val, s.test])
        assert len(covered) == len(y)


def test_random_folds_cover_every_row_once_as_test(data):
    y, lots, official = data
    tests = np.concatenate([s.test for s in make_splits("random", y, lots, official)])
    np.testing.assert_array_equal(np.sort(tests), np.arange(len(y)))


def test_random_split_leaks_lots_but_lot_split_does_not(data):
    y, lots, official = data
    rand = make_splits("random", y, lots, official)[0]
    assert np.intersect1d(lots[rand.train], lots[rand.test]).size > 0
    with pytest.raises(ValueError, match="lots shared"):
        check_split(rand, len(y), lots)
    lot = make_splits("lot", y, lots, official)[0]
    assert np.intersect1d(lots[lot.train], lots[lot.test]).size == 0


def test_random_split_is_stratified(data):
    y, lots, official = data
    overall = np.bincount(y, minlength=N_CLASSES) / len(y)
    for s in make_splits("random", y, lots, official):
        frac = np.bincount(y[s.test], minlength=N_CLASSES) / len(s.test)
        np.testing.assert_allclose(frac, overall, atol=0.02)


def test_official_uses_official_test_and_train_lots_only(data):
    y, lots, official = data
    (s,) = official_split(y, lots, official)
    assert (official[s.test] == "test").all()
    assert (official[np.concatenate([s.train, s.val])] == "train").all()


def test_seed_controls_assignment(data):
    y, lots, official = data
    a = make_splits("lot", y, lots, official, seed=1)[0]
    b = make_splits("lot", y, lots, official, seed=1)[0]
    c = make_splits("lot", y, lots, official, seed=2)[0]
    np.testing.assert_array_equal(a.test, b.test)
    assert not np.array_equal(a.test, c.test)


def test_check_split_catches_overlap():
    bad = Split("random", 0, np.array([0, 1]), np.array([1]), np.array([2]))
    with pytest.raises(ValueError, match="shared by train and val"):
        check_split(bad, 3)
    with pytest.raises(ValueError, match="out of range"):
        check_split(Split("random", 0, np.array([0]), np.array([1]), np.array([5])), 3)


@pytest.mark.parametrize("val_frac", [0.0, 0.5, 1.2])
def test_bad_val_frac(data, val_frac):
    y, lots, official = data
    with pytest.raises(ValueError, match="val_frac"):
        make_splits("lot", y, lots, official, val_frac=val_frac)


def test_unknown_scheme(data):
    with pytest.raises(ValueError, match="unknown scheme"):
        make_splits("time", *data)  # type: ignore[arg-type]


def test_save_load_roundtrip_and_fingerprint_guard(data, tmp_path: Path):
    y, lots, official = data
    splits = make_splits("lot", y, lots, official)
    fp = fingerprint(np.arange(len(y)))
    save_splits(splits, tmp_path / "lot.npz", fp)
    loaded = load_splits(tmp_path / "lot.npz", fp)
    assert len(loaded) == len(splits)
    for a, b in zip(splits, loaded, strict=True):
        np.testing.assert_array_equal(a.test, b.test)
        np.testing.assert_array_equal(a.val, b.val)
    with pytest.raises(ValueError, match="Rebuild the splits"):
        load_splits(tmp_path / "lot.npz", fingerprint(np.arange(len(y) - 1)))


def test_make_splits_script(tmp_path: Path):
    root = Path(__file__).resolve().parents[1] / "scripts"
    mods = {}
    for name in ("prepare_wm811k", "make_splits"):
        spec = importlib.util.spec_from_file_location(name, root / f"{name}.py")
        assert spec and spec.loader
        mods[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mods[name])
    raw = tmp_path / "LSWMD.pkl"
    make_fake_lswmd(n_lots=30).to_pickle(raw)
    mods["prepare_wm811k"].main(["--raw", str(raw), "--out", str(tmp_path), "--size", "16"])
    mods["make_splits"].main(
        [
            "--data",
            str(tmp_path / "wm811k_pad16.npz"),
            "--out",
            str(tmp_path / "splits"),
            "--schemes",
            "official",
            "--val-frac",
            "0.25",
        ]
    )
    report = json.loads((tmp_path / "splits" / "splits_report.json").read_text())
    assert report["schemes"]["official"]["lots_shared_by_train_and_test"] == [0]
