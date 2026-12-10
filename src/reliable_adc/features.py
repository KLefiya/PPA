"""Hand-crafted wafer-map features, following Wu, Jang and Chen (2015).

Three groups describe the *defect pattern*:

* ``density``: failure density in 13 regions (a 3x3 grid over the centre plus the
  four edge bands), which separates Center, Edge-Ring, Edge-Loc and Loc.
* ``radon``: mean and standard deviation of the Radon transform of the failure
  image, each resampled to 20 points; captures lines (Scratch) and rings.
* ``geometry``: shape of the largest connected failure region (area, perimeter,
  axis lengths, eccentricity, solidity) plus the number of regions.

A fourth group, ``shortcut``, describes *the wafer, not the defect*: die count,
failure count, failure fraction and original map size. It exists only for the
shortcut audit, where a model trained on these alone shows how much of the
benchmark can be solved without looking at the pattern.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from joblib import Parallel, delayed
from scipy.interpolate import interp1d
from skimage.measure import label, regionprops
from skimage.transform import radon

from reliable_adc.data.processed import WaferArrays

PATTERN_GROUPS = ("density", "radon", "geometry")
ALL_GROUPS = (*PATTERN_GROUPS, "shortcut")
RADON_POINTS = 20
_THETA = np.arange(0.0, 180.0, 2.0)


@lru_cache(maxsize=8)
def _region_map(n: int) -> np.ndarray:
    """Region id (0-12) per pixel of an ``n x n`` map.

    The map is cut into a 5x5 grid. The inner 3x3 cells are regions 0-8; the outer
    ring is grouped into top (9), bottom (10), left (11) and right (12) bands, with
    the corners belonging to the top and bottom bands.
    """
    cuts = np.linspace(0, n, 6).round().astype(int)
    cell = np.searchsorted(cuts[1:], np.arange(n), side="right")  # 0..4 per row/col
    r, c = np.meshgrid(cell, cell, indexing="ij")
    regions = np.full((n, n), -1, dtype=np.int64)
    inner = (r >= 1) & (r <= 3) & (c >= 1) & (c <= 3)
    regions[inner] = (r[inner] - 1) * 3 + (c[inner] - 1)
    regions[r == 0] = 9
    regions[r == 4] = 10
    regions[(c == 0) & ~np.isin(r, [0, 4])] = 11
    regions[(c == 4) & ~np.isin(r, [0, 4])] = 12
    return regions


def density_features(wafer: np.ndarray) -> np.ndarray:
    """Failing-die fraction in 13 regions of a square map (0 where a region has no die)."""
    regions = _region_map(wafer.shape[0]).ravel()
    flat = wafer.ravel()
    dies = np.bincount(regions, weights=(flat > 0).astype(float), minlength=13)
    fails = np.bincount(regions, weights=(flat == 2).astype(float), minlength=13)
    return np.divide(fails, dies, out=np.zeros(13), where=dies > 0)


def radon_features(wafer: np.ndarray) -> np.ndarray:
    """Mean and std of the Radon transform over angles, resampled to 20 points each."""
    image = (wafer == 2).astype(float)
    if not image.any():
        return np.zeros(2 * RADON_POINTS)
    sinogram = radon(image, theta=_THETA, circle=False)
    out = []
    for profile in (sinogram.mean(axis=1), sinogram.std(axis=1)):
        x = np.linspace(0, 1, len(profile))
        out.append(interp1d(x, profile, kind="cubic")(np.linspace(0, 1, RADON_POINTS)))
    return np.concatenate(out)


def geometry_features(wafer: np.ndarray) -> np.ndarray:
    """Shape of the largest 8-connected failure region, normalised by map size."""
    regions = label(wafer == 2, connectivity=2)
    props = regionprops(regions)
    n = wafer.shape[0]
    if not props:
        return np.zeros(7)
    big = max(props, key=lambda p: p.area)
    return np.array(
        [
            big.area / (n * n),
            big.perimeter / (4 * n),
            big.axis_major_length / n,
            big.axis_minor_length / n,
            big.eccentricity,
            big.solidity,
            len(props) / (n * n),
        ]
    )


def _pattern_features(wafer: np.ndarray, groups: Sequence[str]) -> np.ndarray:
    parts = []
    if "density" in groups:
        parts.append(density_features(wafer))
    if "radon" in groups:
        parts.append(radon_features(wafer))
    if "geometry" in groups:
        parts.append(geometry_features(wafer))
    return np.concatenate(parts) if parts else np.zeros(0)


def feature_names(groups: Sequence[str]) -> list[str]:
    names: list[str] = []
    if "density" in groups:
        names += [f"density_c{i}" for i in range(9)] + [
            f"density_{s}" for s in ("top", "bottom", "left", "right")
        ]
    if "radon" in groups:
        names += [f"radon_mean_{i}" for i in range(RADON_POINTS)]
        names += [f"radon_std_{i}" for i in range(RADON_POINTS)]
    if "geometry" in groups:
        names += ["geom_area", "geom_perimeter", "geom_major", "geom_minor"]
        names += ["geom_eccentricity", "geom_solidity", "geom_n_regions"]
    if "shortcut" in groups:
        names += ["die_count", "fail_count", "fail_fraction", "orig_height", "orig_width"]
    return names


def extract_features(
    arrays: WaferArrays, groups: Sequence[str] = PATTERN_GROUPS, n_jobs: int = -1
) -> np.ndarray:
    """Feature matrix for all wafers in ``arrays`` (columns follow :func:`feature_names`)."""
    unknown = set(groups) - set(ALL_GROUPS)
    if unknown:
        raise ValueError(f"unknown feature groups: {sorted(unknown)}")
    pattern = [g for g in groups if g in PATTERN_GROUPS]
    blocks = []
    if pattern:
        rows = Parallel(n_jobs=n_jobs, batch_size=256)(
            delayed(_pattern_features)(w, pattern) for w in arrays.x
        )
        blocks.append(np.vstack(rows))
    if "shortcut" in groups:
        dies = arrays.die_count.astype(float)
        fails = arrays.fail_count.astype(float)
        blocks.append(
            np.column_stack(
                [
                    dies,
                    fails,
                    np.divide(fails, dies, out=np.zeros_like(fails), where=dies > 0),
                    arrays.orig_height.astype(float),
                    arrays.orig_width.astype(float),
                ]
            )
        )
    return np.hstack(blocks).astype(np.float32)
