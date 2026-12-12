"""PatchCore-style reference-free inspection on synthetic circuit tiles."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from reliable_adc.inspection.patchcore import (  # noqa: E402
    PatchCore,
    PatchEmbedder,
    detections_from_map,
    greedy_coreset,
    warp_boxes,
)
from test_inspection import add_defects, make_template, write_fake_deeppcb  # noqa: E402

pytestmark = pytest.mark.torch


def test_greedy_coreset_covers_every_cluster():
    g = torch.Generator().manual_seed(0)
    centres = torch.tensor([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    pts = torch.cat([c + 0.1 * torch.randn(50, 2, generator=g) for c in centres])
    idx = greedy_coreset(pts, 3)
    assert len(set(idx.tolist())) == 3
    assert sorted((idx // 50).tolist()) == [0, 1, 2]
    assert len(greedy_coreset(pts, 1000)) == len(pts)


def test_warp_boxes_moves_and_bounds_boxes():
    boxes = np.array([[10.0, 20.0, 30.0, 40.0]])
    np.testing.assert_allclose(warp_boxes(boxes, np.eye(2, 3)), boxes)
    shift = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, -2.0]])
    np.testing.assert_allclose(warp_boxes(boxes, shift), [[15, 18, 35, 38]])
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])  # 90 degrees: bounds must stay ordered
    out = warp_boxes(boxes, rot)
    assert (out[:, 2] > out[:, 0]).all() and (out[:, 3] > out[:, 1]).all()
    assert warp_boxes(np.zeros((0, 4)), shift).shape == (0, 4)


def test_detections_from_map_boxes_regions_by_peak():
    m = np.zeros((64, 64), np.float32)
    m[10:20, 10:20] = 1.0
    m[40:42, 40:42] = 2.0  # too small for min_area
    m[30:40, 50:60] = 0.6
    boxes, scores = detections_from_map(m, 0.5, min_area=20)
    assert len(boxes) == 2
    np.testing.assert_allclose(boxes[np.argmax(scores)], [10, 10, 19, 19])


def test_memory_of_a_template_flags_only_the_defects():
    template = make_template(seed=0)
    test, gt, _ = add_defects(template)
    torch.manual_seed(0)
    model = PatchCore(PatchEmbedder("resnet18", pretrained=False, dim=64))
    # keep every patch: scoring the template itself must give (almost) zero
    model.fit(template[None], coreset=10**6, presample=10**6)
    assert model.n_bank == (template.shape[0] // 8) ** 2
    normal, defect = model.score(np.stack([template, test]))
    assert normal.shape == template.shape
    assert normal.max() < 0.05 * defect.max()  # cdist round-off only
    x1, y1, x2, y2 = gt[0].astype(int)
    inside = defect[y1 : y2 + 1, x1 : x2 + 1].max()
    assert inside > np.median(defect) and inside > 0


def test_run_patchcore_script(tmp_path):
    root = tmp_path / "PCBData"
    write_fake_deeppcb(root, n=4, list_name="trainval.txt")
    write_fake_deeppcb(root, n=2, list_name="test.txt")
    spec = importlib.util.spec_from_file_location("run_patchcore", Path("scripts/run_patchcore.py"))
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
            "--arch",
            "resnet18",
            "--no-pretrained",
            "--dim",
            "32",
            "--coreset",
            "200",
            "--tune",
            "2",
            "--levels",
            "none",
            "strong",
        ]
    )
    res = json.loads((out / "results.json").read_text())
    assert res["n_bank_images"] == res["n_templates"] == 2 and res["n_tune"] == 2
    assert res["n_bank"] == 200 and set(res["tuning"]) == {"none", "strong"}
    assert [e["level"] for e in res["levels"]] == ["none", "strong"]
    for e in res["levels"]:
        assert e["metrics"]["n_images"] == 2 and 0 <= e["metrics"]["recall_hit"] <= 1
    assert 0 <= res["image_auroc"] <= 1
    assert "| strong |" in (out / "summary.md").read_text()
    # a bank with perturbed copies holds one extra image per template and level
    out3 = tmp_path / "out3"
    mod.main([*mod_args(root, out3), "--bank-levels", "mild", "strong"])
    res3 = json.loads((out3 / "results.json").read_text())
    assert res3["n_templates"] == 2 and res3["n_bank_images"] == 6


def test_image_auroc_ranks_defect_images_above_templates(tmp_path):
    from reliable_adc.inspection import deeppcb

    root = tmp_path / "PCBData"
    write_fake_deeppcb(root, n=3)
    spec = importlib.util.spec_from_file_location("rp2", Path("scripts/run_patchcore.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pairs = deeppcb.read_list(root, "test.txt")
    torch.manual_seed(0)
    model = PatchCore(PatchEmbedder("resnet18", pretrained=False, dim=64))
    # the memory holds these very templates, so every defect image scores higher
    model.fit(np.stack([deeppcb.load_gray(p.template_path) for p in pairs]), 10**6, 10**7)
    assert mod.image_auroc(model, pairs, batch=2) == 1.0


def mod_args(root: Path, out: Path) -> list[str]:
    return [
        "--root", str(root), "--out", str(out), "--arch", "resnet18", "--no-pretrained",
        "--dim", "32", "--coreset", "200", "--tune", "2", "--levels", "strong",
    ]  # fmt: skip


def test_margin_is_applied_in_template_coordinates(tmp_path):
    from reliable_adc.inspection import deeppcb
    from reliable_adc.inspection.evaluate import central

    root = tmp_path / "PCBData"
    write_fake_deeppcb(root, n=1)
    spec = importlib.util.spec_from_file_location("rp", Path("scripts/run_patchcore.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pair = deeppcb.read_list(root, "test.txt")[0]
    template, _, gt, _ = deeppcb.load_pair(pair)
    n_ref = int(central(gt, template.shape, mod.MARGIN).sum())
    for level in ("none", "mild", "strong"):
        moved, g, labels, back = mod.perturbed(pair, level, seed=0)
        assert len(g) == len(labels) == n_ref
        # moving the scored boxes back recovers their template-coordinate centres
        np.testing.assert_array_equal(mod.in_region(g, back, moved.shape), np.ones(n_ref, bool))
