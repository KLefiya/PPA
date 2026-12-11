"""Fake Carinthia-S dataset on disk, shared by the SEM tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from reliable_adc.sem import carinthia

COUNTS = {1: 12, 2: 3, 3: 40, 4: 15, 5: 2, 6: 12}  # same shape as the real 55/8/4008/289/4/227


def fake_sem(label: int, rng: np.random.Generator, size: int = 96) -> tuple[np.ndarray, np.ndarray]:
    """Textured background, a blob for defect classes, and the class-dependent border strip."""
    image = rng.normal(70, 12, (size, size)).clip(0, 255).astype(np.uint8)
    mask = np.zeros((size, size), np.uint8)
    if label != carinthia.NO_DEFECT_LABEL:
        c = (int(rng.integers(30, 66)), int(rng.integers(30, 66)))
        cv2.circle(mask, c, 4 + 2 * label, 255, -1)
        image[mask > 0] = 160 + 10 * label
    strip = 2 if label == carinthia.NO_DEFECT_LABEL else 3
    image[:, -strip:] = 0
    return image, mask


def write_fake_carinthia(root: Path, with_masks: bool = True, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    data = root / "data"
    (data / "images").mkdir(parents=True)
    (data / "masks").mkdir()
    rows = []
    i = 0
    for label, n in COUNTS.items():
        for _ in range(n):
            name = f"{i:032x}"
            image, mask = fake_sem(label, rng)
            cv2.imwrite(str(data / "images" / f"{name}.jpg"), image)
            if i == 0:  # one RGBA, anti-aliased mask like the real data
                rgba = cv2.cvtColor(cv2.GaussianBlur(mask, (5, 5), 1), cv2.COLOR_GRAY2BGRA)
                cv2.imwrite(str(data / "masks" / f"{name}.png"), rgba)
            else:
                cv2.imwrite(str(data / "masks" / f"{name}.png"), mask)
            if with_masks:
                rows.append(f"images/{name}.jpg;masks/{name}.png;{name};{label}")
            else:
                rows.append(f"data/images/{name}.jpg;{name}.jpg;{label}")
            i += 1
    if with_masks:
        (data / "carinthia-s.csv").write_text(
            "image_path;mask_path;filename;label\n" + "\n".join(rows)
        )
    else:
        (data / "carinthia.csv").write_text("image_path;file_name;label\n" + "\n".join(rows))
    return data
