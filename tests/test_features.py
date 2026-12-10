import numpy as np
import pytest

from reliable_adc.data.processed import WaferArrays
from reliable_adc.features import (
    RADON_POINTS,
    _region_map,
    density_features,
    extract_features,
    feature_names,
    geometry_features,
    radon_features,
)


def _wafer(n: int = 32) -> np.ndarray:
    yy, xx = np.mgrid[:n, :n]
    disc = (yy - n / 2 + 0.5) ** 2 + (xx - n / 2 + 0.5) ** 2 <= (n / 2) ** 2
    return disc.astype(np.uint8)


def test_region_map_covers_every_pixel_with_13_regions():
    regions = _region_map(64)
    assert regions.min() == 0
    assert set(np.unique(regions)) == set(range(13))


def test_density_centre_vs_edge():
    w = _wafer()
    centre = w.copy()
    centre[12:20, 12:20] = 2
    d = density_features(centre)
    assert d[4] > 0.9  # middle cell of the 3x3 centre grid
    assert d[9:].max() == 0  # edge bands clean
    ring = w.copy()
    ring[(w == 1) & ~np.pad(np.ones((24, 24), bool), 4)] = 2
    d = density_features(ring)
    assert d[9:].min() > 0.5
    assert d[4] == 0


def test_radon_responds_to_scratch():
    w = _wafer()
    assert not radon_features(w).any()
    scratch = w.copy()
    idx = np.arange(6, 26)
    scratch[idx, idx] = 2
    f = radon_features(scratch)
    assert f.shape == (2 * RADON_POINTS,)
    assert f[RADON_POINTS:].max() > 0  # line gives a peaked, high-variance sinogram


def test_geometry_of_blob():
    w = _wafer()
    assert not geometry_features(w).any()
    w[10:14, 10:20] = 2
    f = geometry_features(w)
    assert f[0] == pytest.approx(40 / 32**2)
    assert f[4] > 0.8  # elongated -> high eccentricity
    assert f[5] == pytest.approx(1.0)  # rectangle is convex


def _arrays(n: int = 6) -> WaferArrays:
    rng = np.random.default_rng(0)
    x = np.stack(
        [np.where((_wafer() == 1) & (rng.random((32, 32)) < 0.1), 2, _wafer()) for _ in range(n)]
    ).astype(np.uint8)
    return WaferArrays(
        x=x,
        y=np.zeros(n, np.int64),
        lot=np.array(["a"] * n),
        wafer_index=np.arange(n, dtype=np.int16),
        official_split=np.array(["train"] * n),
        die_count=np.full(n, 800, np.int32),
        fail_count=np.arange(n, dtype=np.int32),
        orig_height=np.full(n, 30, np.int16),
        orig_width=np.full(n, 34, np.int16),
        source_index=np.arange(n),
    )


ALL = ["density", "radon", "geometry", "shortcut"]


@pytest.mark.parametrize("groups", [[g] for g in ALL] + [ALL])
def test_extract_matches_names(groups):
    feats = extract_features(_arrays(), groups, n_jobs=1)
    assert feats.shape == (6, len(feature_names(groups)))
    assert np.isfinite(feats).all()


def test_shortcut_values():
    feats = extract_features(_arrays(), ["shortcut"], n_jobs=1)
    np.testing.assert_allclose(feats[:, 2], np.arange(6) / 800, rtol=1e-6)


def test_unknown_group():
    with pytest.raises(ValueError, match="unknown feature groups"):
        extract_features(_arrays(), ["texture"])
