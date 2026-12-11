"""Read Carinthia (SEM defect images, CC BY 4.0) and Carinthia-S (same images + masks).

Layout after unzipping ``data.zip``::

    carinthia/data/carinthia.csv        image_path;file_name;label
    carinthia/data/images/<uuid>.jpg
    carinthia_s/data/carinthia-s.csv    image_path;mask_path;filename;label
    carinthia_s/data/images/<uuid>.jpg  (byte-identical to Carinthia's)
    carinthia_s/data/masks/<uuid>.png

Images are 480x480 grayscale. Classes are only numbered 1-6 (no names are
published); class 6 means "no defect visible" (the SEM imaged the area next to the
defect), so its masks are empty. Counts: 1:55, 2:8, 3:4008, 4:289, 5:4, 6:227.

Two properties of the raw files matter:

* **Border shortcut.** Classes 1-5 have a 3 px black strip on the right edge, class 6
  a 2 px strip. A model can separate class 6 from the rest by that strip alone, so
  :data:`CROP` pixels are removed from every side before anything else.
* **Masks are not clean.** About 400 masks have intermediate grey values and four
  are RGB or RGBA, so masks are read as grayscale and thresholded at 127.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

LABELS = (1, 2, 3, 4, 5, 6)
NO_DEFECT_LABEL = 6
CROP = 4  # pixels removed from every side; more than the widest border strip
RAW_SIZE = 480


@dataclass(frozen=True)
class Record:
    name: str  # file stem (uuid)
    image_path: Path
    mask_path: Path | None
    label: int  # 1-6 as published


def read_index(data_dir: Path) -> list[Record]:
    """Read ``carinthia-s.csv`` if present (images + masks), else ``carinthia.csv``."""
    s_csv, c_csv = data_dir / "carinthia-s.csv", data_dir / "carinthia.csv"
    if s_csv.exists():
        path, has_masks = s_csv, True
    elif c_csv.exists():
        path, has_masks = c_csv, False
    else:
        raise FileNotFoundError(f"no carinthia-s.csv or carinthia.csv in {data_dir}")
    records = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f, delimiter=";"):
            image_rel = row["image_path"].strip()
            # carinthia.csv paths start with "data/", which is ``data_dir`` itself
            if image_rel.startswith("data/") and not (data_dir / image_rel).exists():
                image_rel = image_rel[len("data/") :]
            image = data_dir / image_rel
            label = int(row["label"])
            if label not in LABELS:
                raise ValueError(f"unknown label {label} for {image}")
            mask = data_dir / row["mask_path"].strip() if has_masks else None
            records.append(Record(image.stem, image, mask, label))
    if len({r.name for r in records}) != len(records):
        raise ValueError(f"duplicate file names in {path}")
    return records


def crop_border(image: np.ndarray, crop: int = CROP) -> np.ndarray:
    return image[crop:-crop, crop:-crop] if crop > 0 else image


def load_image(path: Path, crop: int = CROP) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return crop_border(image, crop)


def load_mask(path: Path, crop: int = CROP) -> np.ndarray:
    """Binary ``uint8`` mask (0/1); RGB, RGBA and anti-aliased masks are normalised."""
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    return crop_border((mask > 127).astype(np.uint8), crop)


def border_features(image: np.ndarray, width: int = 4) -> np.ndarray:
    """Mean intensity and share of near-black pixels in each of the 4 edge strips.

    Used to audit the border shortcut: these 8 numbers carry no defect information,
    so a classifier that does well on them is reading acquisition artefacts.
    """
    strips = (
        image[:, -width:],
        image[:, :width],
        image[:width, :],
        image[-width:, :],
    )
    feats = []
    for s in strips:
        s = s.astype(float)
        feats += [s.mean(), (s < 10).mean()]
    return np.asarray(feats)
