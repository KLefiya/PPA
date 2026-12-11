"""Reference-comparison inspection on synthetic circuit tiles (no DeepPCB needed)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from reliable_adc.inspection import deeppcb, perturb, register
from reliable_adc.inspection.detect import DetectorConfig, detect, difference_masks
from reliable_adc.inspection.evaluate import (
    average_precision,
    expand_boxes,
    iou_matrix,
    match_hit,
    match_iou,
    score_image,
    summarise,
)

SIZE = 256


def make_template(seed: int = 0, size: int = SIZE) -> np.ndarray:
    """Two-level tile with traces and pads, like a binarised DeepPCB image."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), np.uint8)
    for _ in range(10):
        y = int(rng.integers(10, size - 10))
        cv2.line(img, (5, y), (size - 5, y), 255, int(rng.integers(3, 7)))
    for _ in range(8):
        x = int(rng.integers(10, size - 10))
        cv2.line(img, (x, 5), (x, size - 5), 255, int(rng.integers(3, 7)))
    for _ in range(12):
        c = (int(rng.integers(15, size - 15)), int(rng.integers(15, size - 15)))
        cv2.circle(img, c, int(rng.integers(4, 9)), 255, -1)
    return img


def _central(mask: np.ndarray, margin: int = 40) -> np.ndarray:
    out = np.zeros_like(mask)
    out[margin:-margin, margin:-margin] = mask[margin:-margin, margin:-margin]
    return out


def add_defects(template: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Insert one extra-copper blob and one hole cut into a trace; return image and boxes."""
    test = template.copy()
    boxes, labels = [], []
    # extra material on empty substrate
    ys, xs = np.where(_central(cv2.dilate(template, np.ones((25, 25), np.uint8)) == 0))
    y, x = int(ys[len(ys) // 2]), int(xs[len(xs) // 2])
    cv2.circle(test, (x, y), 5, 255, -1)
    boxes.append((x - 7, y - 7, x + 7, y + 7))
    labels.append(deeppcb.CLASSES.index("copper"))
    # missing material inside copper
    ys, xs = np.where(_central(cv2.erode(template, np.ones((11, 11), np.uint8)) == 255))
    y, x = int(ys[len(ys) // 3]), int(xs[len(xs) // 3])
    cv2.circle(test, (x, y), 4, 0, -1)
    boxes.append((x - 6, y - 6, x + 6, y + 6))
    labels.append(deeppcb.CLASSES.index("pin-hole"))
    return test, np.asarray(boxes, float), np.asarray(labels)


# ---------------------------------------------------------------- parsing


def test_parse_annotation_accepts_commas_and_spaces():
    boxes, labels = deeppcb.parse_annotation("10,20,30,40,1\n\n50 60 70 80 6\n")
    np.testing.assert_array_equal(boxes, [[10, 20, 30, 40], [50, 60, 70, 80]])
    np.testing.assert_array_equal(labels, [0, 5])


def test_parse_annotation_orders_corners_and_rejects_bad_type():
    boxes, _ = deeppcb.parse_annotation("30,40,10,20,2")
    np.testing.assert_array_equal(boxes, [[10, 20, 30, 40]])
    with pytest.raises(ValueError):
        deeppcb.parse_annotation("1,2,3,4,7")
    with pytest.raises(ValueError):
        deeppcb.parse_annotation("1,2,3,4")


def write_fake_deeppcb(root: Path, n: int = 3, list_name: str = "test.txt") -> None:
    lines = []
    for i in range(n):
        sid = f"{20085000 + i}"
        img_dir = root / "group20085" / "20085"
        ann_dir = root / "group20085" / "20085_not"
        img_dir.mkdir(parents=True, exist_ok=True)
        ann_dir.mkdir(parents=True, exist_ok=True)
        template = make_template(seed=i)
        test, boxes, labels = add_defects(template)
        cv2.imwrite(str(img_dir / f"{sid}_temp.jpg"), template)
        cv2.imwrite(str(img_dir / f"{sid}_test.jpg"), test)
        (ann_dir / f"{sid}.txt").write_text(
            "\n".join(
                f"{int(b[0])},{int(b[1])},{int(b[2])},{int(b[3])},{lab + 1}"
                for b, lab in zip(boxes, labels, strict=True)
            )
        )
        lines.append(f"group20085/20085/{sid}.jpg group20085/20085_not/{sid}.txt")
    (root / list_name).write_text("\n".join(lines) + "\n")


def test_read_list_and_load_pair(tmp_path):
    write_fake_deeppcb(tmp_path, n=2)
    pairs = deeppcb.read_list(tmp_path, "test.txt")
    assert [p.sample_id for p in pairs] == ["20085000", "20085001"]
    template, test, boxes, labels = deeppcb.load_pair(pairs[0])
    assert template.shape == test.shape == (SIZE, SIZE)
    assert template.dtype == np.uint8
    assert boxes.shape == (2, 4) and len(labels) == 2


# ---------------------------------------------------------------- registration


@pytest.mark.parametrize("method", ["phase", "ecc"])
def test_registration_recovers_subpixel_shift(method):
    template = make_template()
    mis = perturb.Misalignment(dx=3.4, dy=-2.7)
    moved, true_warp = perturb.apply(template, mis, np.random.default_rng(0))
    warp = register.estimate(template, moved, method)
    assert register.warp_error(warp, true_warp, template.shape) < 0.25


def test_ecc_recovers_rotation_that_phase_cannot():
    template = make_template()
    mis = perturb.Misalignment(dx=2.0, dy=1.0, angle_deg=1.5, gain=1.2, offset=-20)
    moved, true_warp = perturb.apply(template, mis, np.random.default_rng(0))
    err_phase = register.warp_error(
        register.estimate(template, moved, "phase"), true_warp, template.shape
    )
    err_ecc = register.warp_error(
        register.estimate(template, moved, "ecc"), true_warp, template.shape
    )
    assert err_ecc < 0.3 < err_phase


def test_align_undoes_the_perturbation():
    template = make_template()
    moved, true_warp = perturb.apply(
        template, perturb.Misalignment(dx=4, dy=-3, angle_deg=1), np.random.default_rng(0)
    )
    back = register.align(moved, true_warp)
    inner = (slice(20, -20), slice(20, -20))
    # interpolation softens edges; only a wrong warp flips whole pixels
    flipped = np.abs(back[inner].astype(int) - template[inner].astype(int)) > 128
    assert flipped.mean() < 0.01
    wrong = register.align(moved, register.identity())
    assert (np.abs(wrong[inner].astype(int) - template[inner].astype(int)) > 128).mean() > 0.05


def test_sample_misalignment_levels():
    rng = np.random.default_rng(0)
    assert perturb.sample_misalignment(rng, "none") == perturb.Misalignment()
    strong = [perturb.sample_misalignment(rng, "strong") for _ in range(50)]
    assert max(abs(m.dx) for m in strong) <= 10 and max(abs(m.angle_deg) for m in strong) <= 2
    with pytest.raises(ValueError):
        perturb.sample_misalignment(rng, "extreme")


# ---------------------------------------------------------------- detection


def test_tolerant_difference_ignores_one_pixel_edge_shift():
    ref = np.zeros((40, 40), np.uint8)
    ref[10:30, 10:20] = 1
    shifted = np.roll(ref, 1, axis=1)
    extra, missing = difference_masks(ref, shifted, tolerance=1)
    assert extra.sum() == 0 and missing.sum() == 0
    extra0, missing0 = difference_masks(ref, shifted, tolerance=0)
    assert extra0.sum() > 0 and missing0.sum() > 0


def test_detect_finds_both_defects_with_polarity():
    template = make_template()
    test, gt, _ = add_defects(template)
    dets = detect(template, test)
    det_in_gt, gt_found = match_hit(dets.boxes, gt)
    assert gt_found.all()
    assert det_in_gt.all(), "no false alarms on a clean pair"
    # first defect is extra material, second is missing material
    pol_by_gt = [dets.polarity[match_hit(dets.boxes, gt[i : i + 1])[0]][0] for i in range(2)]
    assert pol_by_gt == [1, -1]


def test_registration_removes_false_alarms_from_misalignment():
    template = make_template()
    test, gt, labels = add_defects(template)
    rng = np.random.default_rng(1)
    moved, _ = perturb.apply(
        test, perturb.Misalignment(dx=3.3, dy=-2.2, angle_deg=0.8, gain=0.9, noise_sigma=3), rng
    )
    fa = {}
    for method in ("none", "ecc"):
        aligned = register.align(moved, register.estimate(template, moved, method))
        dets = detect(template, aligned, DetectorConfig())
        inner = (dets.boxes[:, :2] > 20).all(1) & (dets.boxes[:, 2:] < SIZE - 20).all(1)
        res = score_image(dets.boxes[inner], dets.scores[inner], gt, labels)
        fa[method] = int((~res.tp_hit).sum())
        if method == "ecc":
            assert res.found_hit.all()
    assert fa["ecc"] <= 1 < fa["none"]


# ---------------------------------------------------------------- evaluation


def test_iou_and_greedy_matching():
    gt = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float)
    det = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], float)
    assert iou_matrix(det, gt)[0, 0] == pytest.approx(1.0)
    tp, found = match_iou(det, np.array([0.5, 0.9, 0.1]), gt)
    # the higher-scored overlapping box takes the match; the exact one becomes a duplicate
    np.testing.assert_array_equal(tp, [False, True, False])
    np.testing.assert_array_equal(found, [True, False])


def test_average_precision_perfect_and_empty():
    assert average_precision(np.array([True, True]), np.array([2.0, 1.0]), 2) == pytest.approx(1.0)
    assert average_precision(np.array([False, True]), np.array([2.0, 1.0]), 1) == pytest.approx(0.5)
    assert np.isnan(average_precision(np.array([], bool), np.array([]), 0))


def test_summarise_counts():
    gt = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float)
    det = np.array([[1, 1, 9, 9], [100, 100, 110, 110]], float)
    r = score_image(det, np.array([2.0, 1.0]), gt, np.array([0, 5]))
    s = summarise([r], 6)
    assert s["recall_hit"] == pytest.approx(0.5)
    assert s["precision_hit"] == pytest.approx(0.5)
    assert s["false_alarms_per_image"] == pytest.approx(1.0)
    assert s["recall_hit_by_class"][0] == 1.0 and s["recall_hit_by_class"][5] == 0.0
    assert np.isnan(s["recall_hit_by_class"][2])


def test_run_refcompare_script(tmp_path):
    import importlib.util

    root = tmp_path / "PCBData"
    write_fake_deeppcb(root, n=3)
    spec = importlib.util.spec_from_file_location(
        "run_refcompare", Path("scripts/run_refcompare.py")
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "out"
    mod.main(
        [
            "--root",
            str(root),
            "--out",
            str(out),
            "--levels",
            "none",
            "mild",
            "--methods",
            "none",
            "ecc",
        ]
    )
    payload = json.loads((out / "results.json").read_text())
    assert payload["n_pairs"] == 3 and len(payload["entries"]) == 4
    clean = next(e for e in payload["entries"] if e["level"] == "none" and e["method"] == "none")
    assert clean["metrics"]["recall_hit"] == pytest.approx(1.0)
    assert "| mild | ecc |" in (out / "summary.md").read_text()


def test_perturbations_do_not_depend_on_which_levels_are_run(tmp_path):
    import importlib.util

    root = tmp_path / "PCBData"
    write_fake_deeppcb(root, n=1)
    spec = importlib.util.spec_from_file_location("rc", Path("scripts/run_refcompare.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pair = deeppcb.read_list(root, "test.txt")[0]
    cfg = DetectorConfig()
    all_levels = mod.process_pair(pair, ["none", "mild", "strong"], ["ecc"], cfg, seed=0)
    only_strong = mod.process_pair(pair, ["strong"], ["ecc"], cfg, seed=0)
    assert all_levels[2]["reg_error_px"] == only_strong[0]["reg_error_px"]
    with pytest.raises(ValueError):
        mod.process_pair(pair, ["extreme"], ["ecc"], cfg, seed=0)


def test_phase_correlation_is_not_fooled_by_a_periodic_layout():
    """Parallel traces 12 px apart: an unconstrained peak search can jump one pitch."""
    img = np.zeros((SIZE, SIZE), np.uint8)
    for y in range(6, SIZE, 12):
        cv2.line(img, (0, y), (SIZE - 1, y), 255, 4)
    cv2.circle(img, (100, 130), 9, 255, -1)  # one non-periodic feature
    moved, true_warp = perturb.apply(
        img, perturb.Misalignment(dx=2.5, dy=7.2), np.random.default_rng(0)
    )
    for method in ("phase", "ecc"):
        err = register.warp_error(register.estimate(img, moved, method), true_warp, img.shape)
        assert err < 1.0, method


def test_ecc_rejects_a_diverged_result():
    template = make_template()
    noise = np.random.default_rng(0).integers(0, 255, template.shape).astype(np.uint8)
    start = register.identity()
    warp = register.estimate_rigid_ecc(template, noise, init=start, max_shift=2.0)
    assert register.warp_error(warp, start, template.shape) <= 2.0


def test_expand_boxes_keeps_centres_and_grows_small_boxes():
    boxes = np.array([[10, 10, 14, 12], [50, 50, 100, 90]], float)
    out = expand_boxes(boxes, (20, 20), (200, 200))
    np.testing.assert_allclose(out[0], [2, 1, 22, 21])
    np.testing.assert_allclose(out[1], boxes[1])
    np.testing.assert_allclose(
        expand_boxes(np.array([[0, 0, 2, 2]], float), (20, 20), (50, 50))[0], [0, 0, 11, 11]
    )
    assert expand_boxes(boxes, None, (200, 200)) is boxes


def test_tuning_uses_training_pairs_and_records_the_grid(tmp_path):
    import importlib.util

    root = tmp_path / "PCBData"
    write_fake_deeppcb(root, n=2)
    write_fake_deeppcb(root, n=3, list_name="trainval.txt")
    spec = importlib.util.spec_from_file_location("rc2", Path("scripts/run_refcompare.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "out"
    mod.main(
        [
            "--root",
            str(root),
            "--out",
            str(out),
            "--levels",
            "mild",
            "--methods",
            "ecc",
            "--tune",
            "3",
        ]
    )
    payload = json.loads((out / "results.json").read_text())
    assert len(payload["tuning"]) == 12
    best = max(payload["tuning"], key=lambda t: t["f1_hit"])
    assert payload["detector"] == best["config"]
    assert payload["min_box_wh"] == [13.0, 13.0]  # median of the 14 px and 12 px fake boxes
