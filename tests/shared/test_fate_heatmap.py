'''
Run directly: python3 tests/shared/test_fate_heatmap.py
'''
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from shared.fate_heatmap import compute_fate_grids, plot_fate_fraction_heatmap, plot_dominant_fate_heatmap

CATEGORIES = ['dying', 'persisting', 'slow_prolif', 'fast_prolif']


def test_compute_fate_grids_hand_computed_four_quadrants():
    # 2x2 grid over [0, 2] x [0, 2] - one quadrant per category, 3 cells
    # each, so every bin's fraction for its OWN category must be 1.0 and
    # 0.0 for every other category, and its dominant category must be
    # the one placed there
    dim_0 = np.array([0.5, 0.5, 0.5,   1.5, 1.5, 1.5,   0.5, 0.5, 0.5,   1.5, 1.5, 1.5])
    dim_1 = np.array([0.5, 0.5, 0.5,   0.5, 0.5, 0.5,   1.5, 1.5, 1.5,   1.5, 1.5, 1.5])
    subclass = np.array(
        ['dying'] * 3 + ['persisting'] * 3 + ['slow_prolif'] * 3 + ['fast_prolif'] * 3
    )

    xedges, yedges, counts, fractions, dominant = compute_fate_grids(
        dim_0, dim_1, subclass, CATEGORIES, bins=2, xlim=(0, 2), ylim=(0, 2), min_count=1,
    )

    assert np.allclose(xedges, [0, 1, 2])
    assert np.allclose(yedges, [0, 1, 2])
    assert np.array_equal(counts, [[3, 3], [3, 3]])

    # bin (x=0, y=0) -> 'dying' quadrant
    assert fractions['dying'][0, 0] == 1.0
    assert fractions['persisting'][0, 0] == 0.0
    assert fractions['slow_prolif'][0, 0] == 0.0
    assert fractions['fast_prolif'][0, 0] == 0.0
    assert dominant[0, 0] == 'dying'

    # bin (x=1, y=0) -> 'persisting' quadrant
    assert fractions['persisting'][1, 0] == 1.0
    assert dominant[1, 0] == 'persisting'

    # bin (x=0, y=1) -> 'slow_prolif' quadrant
    assert fractions['slow_prolif'][0, 1] == 1.0
    assert dominant[0, 1] == 'slow_prolif'

    # bin (x=1, y=1) -> 'fast_prolif' quadrant
    assert fractions['fast_prolif'][1, 1] == 1.0
    assert dominant[1, 1] == 'fast_prolif'

    print("PASS: compute_fate_grids matches hand-computed fractions/dominant for 4 clean quadrants")


def test_compute_fate_grids_mixed_bin_fraction():
    # a single bin with a known, non-trivial mix: 3 dying, 1 persisting
    # -> fraction_dying = 0.75, fraction_persisting = 0.25, dominant = 'dying'
    dim_0 = np.array([0.1, 0.2, 0.3, 0.4])
    dim_1 = np.array([0.1, 0.2, 0.3, 0.4])
    subclass = np.array(['dying', 'dying', 'dying', 'persisting'])

    xedges, yedges, counts, fractions, dominant = compute_fate_grids(
        dim_0, dim_1, subclass, CATEGORIES, bins=1, xlim=(0, 1), ylim=(0, 1), min_count=1,
    )

    assert counts[0, 0] == 4
    assert fractions['dying'][0, 0] == 0.75
    assert fractions['persisting'][0, 0] == 0.25
    assert fractions['slow_prolif'][0, 0] == 0.0
    assert fractions['fast_prolif'][0, 0] == 0.0
    assert dominant[0, 0] == 'dying'

    print("PASS: compute_fate_grids computes the correct fraction for a known mixed bin")


def test_compute_fate_grids_masks_bins_below_min_count():
    # one bin with 2 cells, min_count=5 -> must be masked (NaN fraction,
    # None dominant), not silently showing a 100%/0% estimate from
    # almost no data
    dim_0 = np.array([0.1, 0.2])
    dim_1 = np.array([0.1, 0.2])
    subclass = np.array(['dying', 'dying'])

    xedges, yedges, counts, fractions, dominant = compute_fate_grids(
        dim_0, dim_1, subclass, CATEGORIES, bins=1, xlim=(0, 1), ylim=(0, 1), min_count=5,
    )

    assert counts[0, 0] == 2
    assert np.isnan(fractions['dying'][0, 0])
    assert dominant[0, 0] is None

    print("PASS: compute_fate_grids masks out a bin with fewer than min_count cells")


def test_compute_fate_grids_rejects_unknown_category():
    dim_0 = np.array([0.1, 0.2])
    dim_1 = np.array([0.1, 0.2])
    subclass = np.array(['dying', 'some_unknown_label'])

    try:
        compute_fate_grids(dim_0, dim_1, subclass, CATEGORIES, bins=1, xlim=(0, 1), ylim=(0, 1))
        assert False, "expected an AssertionError for an unrecognized subclass value"
    except AssertionError as e:
        assert 'some_unknown_label' in str(e)

    print("PASS: compute_fate_grids rejects a subclass value not in categories")


def test_compute_fate_grids_fractions_sum_to_one_per_populated_bin():
    # every populated bin's fractions across all 4 categories must sum
    # to exactly 1.0 - a basic sanity invariant of a true partition
    rng = np.random.default_rng(0)
    n = 400
    dim_0 = rng.uniform(0, 10, n)
    dim_1 = rng.uniform(0, 10, n)
    subclass = rng.choice(CATEGORIES, size=n)

    xedges, yedges, counts, fractions, dominant = compute_fate_grids(
        dim_0, dim_1, subclass, CATEGORIES, bins=5, xlim=(0, 10), ylim=(0, 10), min_count=1,
    )

    total = sum(fractions[c] for c in CATEGORIES)
    populated = counts > 0
    assert np.allclose(total[populated], 1.0), "fractions across categories must sum to 1 in every populated bin"

    print("PASS: compute_fate_grids's per-category fractions sum to 1 in every populated bin")


def test_plot_fate_fraction_heatmap_runs_without_error():
    dim_0 = np.array([0.5, 1.5, 0.5, 1.5])
    dim_1 = np.array([0.5, 0.5, 1.5, 1.5])
    subclass = np.array(['dying', 'persisting', 'slow_prolif', 'fast_prolif'])
    xedges, yedges, counts, fractions, dominant = compute_fate_grids(
        dim_0, dim_1, subclass, CATEGORIES, bins=2, xlim=(0, 2), ylim=(0, 2), min_count=1,
    )

    fig, ax = plt.subplots()
    mesh = plot_fate_fraction_heatmap(ax, xedges, yedges, fractions['dying'], overall_fraction=0.25,
                                       title='dying', embedding_label='UMAP')
    assert mesh is not None
    plt.close(fig)

    print("PASS: plot_fate_fraction_heatmap runs without error")


def test_plot_dominant_fate_heatmap_runs_without_error():
    dim_0 = np.array([0.5, 1.5, 0.5, 1.5])
    dim_1 = np.array([0.5, 0.5, 1.5, 1.5])
    subclass = np.array(['dying', 'persisting', 'slow_prolif', 'fast_prolif'])
    xedges, yedges, counts, fractions, dominant = compute_fate_grids(
        dim_0, dim_1, subclass, CATEGORIES, bins=2, xlim=(0, 2), ylim=(0, 2), min_count=1,
    )

    category_colors = {'dying': 'black', 'persisting': 'blue', 'slow_prolif': 'orange', 'fast_prolif': 'red'}
    fig, ax = plt.subplots()
    mesh = plot_dominant_fate_heatmap(ax, xedges, yedges, dominant, CATEGORIES, category_colors,
                                       title='dominant fate', embedding_label='UMAP')
    assert mesh is not None
    plt.close(fig)

    print("PASS: plot_dominant_fate_heatmap runs without error")


if __name__ == '__main__':
    test_compute_fate_grids_hand_computed_four_quadrants()
    test_compute_fate_grids_mixed_bin_fraction()
    test_compute_fate_grids_masks_bins_below_min_count()
    test_compute_fate_grids_rejects_unknown_category()
    test_compute_fate_grids_fractions_sum_to_one_per_populated_bin()
    test_plot_fate_fraction_heatmap_runs_without_error()
    test_plot_dominant_fate_heatmap_runs_without_error()
    print("\nAll tests passed.")
