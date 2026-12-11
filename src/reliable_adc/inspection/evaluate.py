"""Score detections against ground-truth boxes.

Two matching rules are reported:

* ``iou``: the DeepPCB protocol, a detection matches an unmatched ground-truth box
  with IoU > 0.33, greedily in order of score.
* ``hit``: a ground-truth defect counts as found if a detection's centre falls inside
  its box. In production review this is what matters (the defect gets flagged and an
  SEM image is taken), and it does not penalise a component box that is tighter
  or looser than the annotator's box.

The protocol's own detection AP is class-aware; here the comparison is
class-agnostic because the classical detector only knows polarity, not class.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

IOU_THRESHOLD = 0.33


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def match_iou(
    det: np.ndarray, scores: np.ndarray, gt: np.ndarray, threshold: float = IOU_THRESHOLD
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy matching by score; returns ``(det_is_tp, gt_is_found)``."""
    order = np.argsort(-scores, kind="stable")
    iou = iou_matrix(det, gt)
    tp = np.zeros(len(det), bool)
    found = np.zeros(len(gt), bool)
    for i in order:
        if len(gt) == 0:
            break
        cand = np.where(~found, iou[i], -1.0)
        j = int(np.argmax(cand))
        if cand[j] > threshold:
            tp[i] = True
            found[j] = True
    return tp, found


def match_hit(det: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(det_inside_some_gt, gt_contains_some_det_centre)``."""
    if len(det) == 0 or len(gt) == 0:
        return np.zeros(len(det), bool), np.zeros(len(gt), bool)
    cx = (det[:, 0] + det[:, 2]) / 2
    cy = (det[:, 1] + det[:, 3]) / 2
    inside = (
        (cx[:, None] >= gt[None, :, 0])
        & (cx[:, None] <= gt[None, :, 2])
        & (cy[:, None] >= gt[None, :, 1])
        & (cy[:, None] <= gt[None, :, 3])
    )
    return inside.any(axis=1), inside.any(axis=0)


def expand_boxes(
    boxes: np.ndarray, min_size: tuple[float, float] | None, shape: tuple[int, int]
) -> np.ndarray:
    """Grow boxes about their centre to at least ``(width, height)``, clipped to the image.

    DeepPCB annotators drew loose boxes of fairly uniform size around each defect,
    while a difference component is tight (a 3 px mousebite gives a 3 px box), so
    IoU > 0.33 fails even when the right spot is found. Growing detections to the
    median annotated size, estimated on the training list, matches the convention
    without looking at test labels. Centres, and so the hit rule, do not change.
    """
    if min_size is None or len(boxes) == 0:
        return boxes
    h, w = shape
    out = boxes.astype(float).copy()
    cx, cy = (out[:, 0] + out[:, 2]) / 2, (out[:, 1] + out[:, 3]) / 2
    half_w = np.maximum(out[:, 2] - out[:, 0], min_size[0]) / 2
    half_h = np.maximum(out[:, 3] - out[:, 1], min_size[1]) / 2
    out[:, 0], out[:, 2] = np.clip(cx - half_w, 0, w - 1), np.clip(cx + half_w, 0, w - 1)
    out[:, 1], out[:, 3] = np.clip(cy - half_h, 0, h - 1), np.clip(cy + half_h, 0, h - 1)
    return out


def central(boxes: np.ndarray, shape: tuple[int, int], margin: int) -> np.ndarray:
    """Boxes whose centre lies at least ``margin`` px inside the image."""
    h, w = shape
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    return (cx >= margin) & (cx < w - margin) & (cy >= margin) & (cy < h - margin)


@dataclass
class ImageResult:
    tp_iou: np.ndarray
    found_iou: np.ndarray
    tp_hit: np.ndarray
    found_hit: np.ndarray
    scores: np.ndarray
    gt_labels: np.ndarray


def score_image(
    det: np.ndarray, scores: np.ndarray, gt: np.ndarray, gt_labels: np.ndarray
) -> ImageResult:
    tp_iou, found_iou = match_iou(det, scores, gt)
    tp_hit, found_hit = match_hit(det, gt)
    return ImageResult(tp_iou, found_iou, tp_hit, found_hit, scores, gt_labels)


def average_precision(tp: np.ndarray, scores: np.ndarray, n_gt: int) -> float:
    """All-point interpolated AP of a ranked detection list."""
    if n_gt == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    tp = tp[order].astype(float)
    cum_tp = np.cumsum(tp)
    recall = cum_tp / n_gt
    precision = cum_tp / np.arange(1, len(tp) + 1)
    r = np.concatenate([[0.0], recall, [recall[-1] if len(recall) else 0.0]])
    p = np.concatenate([[1.0], precision, [0.0]])
    p = np.maximum.accumulate(p[::-1])[::-1]
    return float(np.sum((r[1:] - r[:-1]) * p[1:]))


def summarise(results: Sequence[ImageResult], n_classes: int) -> dict[str, float | list[float]]:
    tp_iou = np.concatenate([r.tp_iou for r in results])
    tp_hit = np.concatenate([r.tp_hit for r in results])
    scores = np.concatenate([r.scores for r in results])
    found_iou = np.concatenate([r.found_iou for r in results])
    found_hit = np.concatenate([r.found_hit for r in results])
    labels = np.concatenate([r.gt_labels for r in results])
    n_det, n_gt = len(scores), len(labels)

    def prf(tp_count: float, found_count: float) -> tuple[float, float, float]:
        p = tp_count / n_det if n_det else float("nan")
        r = found_count / n_gt if n_gt else float("nan")
        f = 2 * p * r / (p + r) if n_det and n_gt and p + r > 0 else 0.0
        return p, r, f

    p_iou, r_iou, f_iou = prf(int(tp_iou.sum()), int(found_iou.sum()))
    p_hit, r_hit, f_hit = prf(int(tp_hit.sum()), int(found_hit.sum()))
    recall_by_class = [
        float(found_hit[labels == k].mean()) if (labels == k).any() else float("nan")
        for k in range(n_classes)
    ]
    return {
        "n_images": len(results),
        "n_gt": n_gt,
        "n_det": n_det,
        "precision_iou": p_iou,
        "recall_iou": r_iou,
        "f1_iou": f_iou,
        "ap_iou": average_precision(tp_iou, scores, n_gt),
        "precision_hit": p_hit,
        "recall_hit": r_hit,
        "f1_hit": f_hit,
        "false_alarms_per_image": float((~tp_hit).sum() / max(len(results), 1)),
        "recall_hit_by_class": recall_by_class,
    }
