from itertools import combinations

import numpy as np
import pytest

from reliable_adc.uncertainty.lot_diagnostic import quantile_bins, randomise, reachable


def test_permutation_conserves_strata_and_is_reproducible():
    g = np.repeat(np.arange(4), 4)
    wrong = g % 2 == 0
    # one outcome per stratum, hence no mobile mistakes
    info, null = randomise(wrong, g, wrong, 19, 0)
    assert info["movable_errors"] == 0
    assert info["pairs"] == 12 and np.all(null == 12)
    info, null = randomise(wrong, g, np.zeros(len(g)), 999, 0)
    assert info["movable_errors"] == 8
    assert null.mean() == pytest.approx(24 * 8 * 7 / (16 * 15), abs=0.25)
    np.testing.assert_array_equal(null, randomise(wrong, g, np.zeros(len(g)), 999, 0)[1])


def test_uniform_probe_ceiling_by_enumeration():
    g = np.array([0, 0, 0, 1, 1, 1, 1])
    y = np.array([1, 1, 0, 1, 1, 1, 0], bool)
    for m in range(len(g) + 1):
        counts = []
        for subset in combinations(range(len(g)), m):
            hit = np.zeros(len(g), bool)
            hit[list(subset)] = True
            counts.append((~hit & y & np.isin(g, g[hit & y])).sum())
        assert reachable(np.array([2, 3]), len(g), m) == pytest.approx(np.mean(counts))


def test_quantile_ties():
    assert len(np.unique(quantile_bins(np.ones(100), 10))) == 1
