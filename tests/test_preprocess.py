import numpy as np
import pytest

from reliable_adc.data.preprocess import die_counts, resize, resize_all, resize_nearest, resize_pad


def test_nearest_identity_and_integer_upscale():
    m = np.arange(12, dtype=np.uint8).reshape(3, 4) % 3
    np.testing.assert_array_equal(resize_nearest(m, 3, 4), m)
    np.testing.assert_array_equal(resize_nearest(m, 6, 8), np.kron(m, np.ones((2, 2), np.uint8)))


@pytest.mark.parametrize("shape", [(26, 26), (30, 34), (52, 17), (300, 202), (1, 5)])
@pytest.mark.parametrize("strategy", ["stretch", "pad"])
def test_resize_keeps_categories_and_size(shape, strategy):
    rng = np.random.default_rng(0)
    m = rng.integers(0, 3, size=shape, dtype=np.uint8)
    out = resize(m, 64, strategy)
    assert out.shape == (64, 64)
    assert out.dtype == np.uint8
    assert set(np.unique(out)) <= {0, 1, 2}


def test_pad_preserves_aspect_and_centres():
    m = np.ones((20, 40), dtype=np.uint8)
    out = resize_pad(m, 64)
    rows = np.flatnonzero(out.any(axis=1))
    cols = np.flatnonzero(out.any(axis=0))
    assert len(cols) == 64
    assert len(rows) == 32
    assert rows[0] == 16  # centred vertically


def test_unknown_strategy():
    with pytest.raises(ValueError, match="unknown resize strategy"):
        resize(np.ones((4, 4), np.uint8), 8, "bilinear")  # type: ignore[arg-type]


def test_empty_map_rejected():
    with pytest.raises(ValueError):
        resize_nearest(np.zeros((0, 4), np.uint8), 8, 8)


def test_resize_all_and_counts():
    maps = [np.array([[0, 1], [2, 2]], np.uint8), np.ones((3, 3), np.uint8)]
    out = resize_all(maps, 8, "stretch")
    assert out.shape == (2, 8, 8)
    dies, fails = die_counts(maps)
    np.testing.assert_array_equal(dies, [3, 9])
    np.testing.assert_array_equal(fails, [2, 0])
