"""Read DeepPCB: aligned template/test pairs with defect boxes.

Layout (https://github.com/tangsanli5201/DeepPCB)::

    PCBData/groupXXXXX/XXXXX/<id>_test.jpg      image with defects
    PCBData/groupXXXXX/XXXXX/<id>_temp.jpg      defect-free template
    PCBData/groupXXXXX/XXXXX_not/<id>.txt       one ``x1,y1,x2,y2,type`` per line
    PCBData/trainval.txt, PCBData/test.txt      one pair per line:
        ``<group>/<sub>/<id>.jpg <group>/<sub>_not/<id>.txt``

Class ids 1-6 are mapped to 0-5. Some annotation files use spaces instead of commas;
both are accepted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

CLASSES = ("open", "short", "mousebite", "spur", "copper", "pin-hole")
IMAGE_SIZE = 640


@dataclass(frozen=True)
class Pair:
    """One template/test pair and its annotation file."""

    sample_id: str
    test_path: Path
    template_path: Path
    annotation_path: Path


def parse_annotation(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Parse annotation text into ``(boxes (n, 4) float, labels (n,) int in [0, 6))``."""
    boxes, labels = [], []
    for line in text.splitlines():
        fields = [f for f in re.split(r"[,\s]+", line.strip()) if f]
        if not fields:
            continue
        if len(fields) != 5:
            raise ValueError(f"expected 5 fields, got {len(fields)}: {line!r}")
        x1, y1, x2, y2, t = (int(float(f)) for f in fields)
        if not 1 <= t <= len(CLASSES):
            raise ValueError(f"unknown defect type {t} in {line!r}")
        boxes.append((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))
        labels.append(t - 1)
    return np.asarray(boxes, dtype=float).reshape(-1, 4), np.asarray(labels, dtype=int)


def read_list(root: Path, list_name: str) -> list[Pair]:
    """Read ``trainval.txt`` / ``test.txt`` under ``root`` (the ``PCBData`` folder)."""
    pairs = []
    for line in (root / list_name).read_text().splitlines():
        if not line.strip():
            continue
        image_rel, ann_rel = line.split()
        image = root / image_rel
        stem = image.stem
        pairs.append(
            Pair(
                sample_id=stem,
                test_path=image.with_name(f"{stem}_test.jpg"),
                template_path=image.with_name(f"{stem}_temp.jpg"),
                annotation_path=root / ann_rel,
            )
        )
    return pairs


def load_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image


def load_pair(pair: Pair) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(template, test, boxes, labels)``; images are ``uint8`` grayscale."""
    boxes, labels = parse_annotation(pair.annotation_path.read_text())
    return load_gray(pair.template_path), load_gray(pair.test_path), boxes, labels


def median_box_size(pairs: list[Pair]) -> tuple[float, float]:
    """Median width and height of annotated boxes (estimated on a training list)."""
    sizes = np.concatenate([parse_annotation(p.annotation_path.read_text())[0] for p in pairs])
    return float(np.median(sizes[:, 2] - sizes[:, 0])), float(np.median(sizes[:, 3] - sizes[:, 1]))
