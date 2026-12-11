"""Carinthia loading, border shortcut, near-duplicates and splits on a fake dataset."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from reliable_adc.sem import carinthia
from reliable_adc.sem.near_duplicates import dhash, group_near_duplicates, hamming_matrix
from reliable_adc.sem.splits import CLOSED_LABELS, check_disjoint, closed_index, make_folds
from sem_fakes import COUNTS, fake_sem, write_fake_carinthia


@pytest.mark.parametrize("with_masks", [True, False])
def test_read_index_both_formats(tmp_path, with_masks):
    data = write_fake_carinthia(tmp_path, with_masks)
    recs = carinthia.read_index(data)
    assert len(recs) == sum(COUNTS.values())
    assert all(r.image_path.exists() for r in recs)
    assert (recs[0].mask_path is not None) == with_masks


def test_mask_loading_normalises_rgba_and_greys(tmp_path):
    data = write_fake_carinthia(tmp_path)
    rec = carinthia.read_index(data)[0]
    mask = carinthia.load_mask(rec.mask_path)  # type: ignore[arg-type]
    assert mask.dtype == np.uint8 and set(np.unique(mask)) <= {0, 1}
    assert mask.shape == (96 - 2 * carinthia.CROP,) * 2
    assert mask.sum() > 0


def test_crop_removes_the_border_shortcut():
    rng = np.random.default_rng(0)
    a, _ = fake_sem(6, rng)
    b, _ = fake_sem(3, rng)
    raw_gap = np.abs(carinthia.border_features(a) - carinthia.border_features(b))
    assert raw_gap[1] > 0.2  # share of black pixels in the right strip differs
    crop_gap = np.abs(
        carinthia.border_features(carinthia.crop_border(a))
        - carinthia.border_features(carinthia.crop_border(b))
    )
    assert crop_gap[1] == 0


def test_dhash_groups_near_duplicates_only():
    rng = np.random.default_rng(0)
    noise = cv2.GaussianBlur(rng.normal(size=(64, 64)).astype(np.float32), (0, 0), 4)
    base = cv2.normalize(noise, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    # a re-image: brightness drift plus slight noise
    near = np.clip(base.astype(int) + 5 + rng.integers(-1, 2, base.shape), 0, 255).astype(np.uint8)
    other = np.ascontiguousarray(base[::-1])
    assert hamming_matrix(np.stack([dhash(base, 16), dhash(near, 16)]))[0, 1] <= 8
    groups = group_near_duplicates([base, near, other])
    assert groups[0] == groups[1] != groups[2]


def test_group_union_is_transitive():
    bits = np.zeros((3, 64), bool)
    bits[1, :3] = True
    bits[2, :6] = True  # 0-1: 3 bits, 1-2: 3 bits, 0-2: 6 bits
    d = hamming_matrix(bits)
    assert d[0, 2] == 6 and d[0, 1] == 3 and d[1, 2] == 3


def test_folds_are_stratified_grouped_and_keep_novel_out():
    labels = np.repeat(list(COUNTS), list(COUNTS.values()))
    groups = np.arange(len(labels))
    groups[5:8] = 5  # a near-duplicate group
    folds = make_folds(labels, groups, n_folds=3, seed=0)
    y = closed_index(labels)
    assert set(y[y >= 0]) == set(range(len(CLOSED_LABELS)))
    tests = np.concatenate([f.test for f in folds])
    assert sorted(tests) == sorted(np.flatnonzero(y >= 0)), "every closed image tested once"
    for f in folds:
        check_disjoint(f, groups)
        assert set(labels[f.novel]) == {2, 5}
        assert not np.isin(labels[np.concatenate([f.train, f.val, f.test])], [2, 5]).any()
        for part in (f.train, f.val, f.test):
            assert np.isin([5, 6, 7], part).sum() in (0, 3), "a group is never split"


def test_check_disjoint_detects_group_leak():
    labels = np.repeat(list(COUNTS), list(COUNTS.values()))
    f = make_folds(labels, np.arange(len(labels)), n_folds=3)[0]
    groups = np.arange(len(labels))
    groups[f.test[0]] = groups[f.train[0]]
    with pytest.raises(ValueError, match="share a group"):
        check_disjoint(f, groups)


def test_prepare_script(tmp_path):
    data = write_fake_carinthia(tmp_path / "raw")
    spec = importlib.util.spec_from_file_location("prep", Path("scripts/prepare_carinthia.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "out"
    mod.main(["--data", str(data), "--out", str(out), "--size", "64", "--n-folds", "3"])
    arr = np.load(out / "carinthia_64.npz")
    assert arr["x"].shape == (sum(COUNTS.values()), 64, 64)
    assert arr["mask"].shape == arr["x"].shape
    report = json.loads((out / "carinthia_report.json").read_text())
    assert report["class_counts"] == {str(k): v for k, v in COUNTS.items()}
    assert report["empty_masks_by_class"]["6"] == COUNTS[6]
    audit = report["border_audit"]
    assert audit["auc_class6_vs_rest_raw"] > 0.95 > audit["auc_class6_vs_rest_cropped"]
    folds = np.load(out / "carinthia_folds.npz")
    assert str(folds["fingerprint"]) == report["fingerprint"]


def test_border_audit_separates_artefact_from_content(tmp_path):
    spec = importlib.util.spec_from_file_location("audit", Path("scripts/audit_border.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    data = write_fake_carinthia(tmp_path / "raw")
    res = mod.audit(carinthia.read_index(data))
    by_class = res["right_black_share_by_class"]
    # class 6 has a 2 px strip in the outer 3 columns (2/3 black), the others 3 px (all black)
    assert by_class["6"]["raw"] == pytest.approx(2 / 3, abs=0.02)
    assert by_class["3"]["raw"] == pytest.approx(1.0, abs=0.02)
    assert all(v["cropped"] < 0.05 for v in by_class.values())
    assert res["separability_right_black_share_raw"] > 0.95
    assert res["separability_right_black_share_cropped"] < 0.65
