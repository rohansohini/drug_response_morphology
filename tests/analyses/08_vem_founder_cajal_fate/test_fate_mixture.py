'''
Run directly: python3 tests/analyses/08_vem_founder_cajal_fate/test_fate_mixture.py
'''
import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT    = os.path.join(os.path.dirname(__file__), '..', '..', '..')
ANALYSIS_DIR = os.path.join(REPO_ROOT, 'analyses', '08_vem_founder_cajal_fate')
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, ANALYSIS_DIR)
from fate_mixture import one_hot_mixture, CATEGORIES


def test_one_hot_mixture_hand_computed():
    subclass = pd.Series(['dying', 'persisting', 'slow_prolif', 'fast_prolif'])
    mixture = one_hot_mixture(subclass)

    expected = np.array([
        [1.0, 0.0, 0.0, 0.0],   # dying
        [0.0, 1.0, 0.0, 0.0],   # persisting
        [0.0, 0.0, 1.0, 0.0],   # slow_prolif
        [0.0, 0.0, 0.0, 1.0],   # fast_prolif
    ])
    assert mixture.shape == (4, 4)
    assert np.array_equal(mixture, expected)

    print("PASS: one_hot_mixture matches a hand-computed 4-category encoding")


def test_one_hot_mixture_repeated_labels():
    # 3 'dying', 1 'fast_prolif' - every row must still be a clean one-hot,
    # not an average/accumulated count
    subclass = pd.Series(['dying', 'dying', 'dying', 'fast_prolif'])
    mixture = one_hot_mixture(subclass)

    assert np.array_equal(mixture[:3], np.tile([1.0, 0.0, 0.0, 0.0], (3, 1)))
    assert np.array_equal(mixture[3], [0.0, 0.0, 0.0, 1.0])

    print("PASS: one_hot_mixture handles repeated labels correctly, one-hot per row")


def test_one_hot_mixture_every_row_sums_to_one():
    rng = np.random.default_rng(0)
    subclass = pd.Series(rng.choice(CATEGORIES, size=200))
    mixture = one_hot_mixture(subclass)

    assert np.allclose(mixture.sum(axis=1), 1.0)
    assert set(np.unique(mixture).tolist()) == {0.0, 1.0}, "a one-hot mixture must only ever contain 0.0 and 1.0"

    print("PASS: every row of one_hot_mixture sums to exactly 1, with only 0/1 entries")


def test_one_hot_mixture_respects_custom_category_order():
    subclass = pd.Series(['b', 'a'])
    mixture = one_hot_mixture(subclass, categories=['a', 'b'])

    assert np.array_equal(mixture, [[0.0, 1.0], [1.0, 0.0]])
    print("PASS: one_hot_mixture respects a custom categories order (column order matches the given list)")


def test_one_hot_mixture_rejects_unknown_category():
    subclass = pd.Series(['dying', 'not_a_real_subclass'])
    try:
        one_hot_mixture(subclass)
    except AssertionError as e:
        assert 'not_a_real_subclass' in str(e)
        print("PASS: one_hot_mixture rejects a subclass value outside the configured categories")
        return
    raise AssertionError("expected one_hot_mixture to raise for an unrecognized subclass value")


def test_one_hot_mixture_output_is_directly_usable_as_a_mixture_matrix():
    # exercises the actual intended use: feed one_hot_mixture's output
    # straight into shared/morphology_predicts_fate.py's existing,
    # already-debugged permutation test, unmodified
    sys.path.insert(0, REPO_ROOT)
    from shared.morphology_predicts_fate import knn_prediction_permutation_test

    rng = np.random.default_rng(0)
    n_per_cluster = 40
    cluster_a = rng.normal(0, 1, (n_per_cluster, 2))
    cluster_b = rng.normal(50, 1, (n_per_cluster, 2))
    points = np.vstack([cluster_a, cluster_b])
    dist = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)

    subclass = pd.Series(['dying'] * n_per_cluster + ['fast_prolif'] * n_per_cluster)
    mixture = one_hot_mixture(subclass)

    observed_errors, null_errors, null_means, p_value, predicted = knn_prediction_permutation_test(
        dist, mixture, k=5, n_permutations=200, seed=0,
    )
    assert observed_errors.mean() < 0.1, "expected near-perfect KNN prediction for two well-separated, one-hot-labeled clusters"
    assert p_value < 0.05

    print("PASS: one_hot_mixture's output works directly as knn_prediction_permutation_test's mixture_matrix")


if __name__ == '__main__':
    test_one_hot_mixture_hand_computed()
    test_one_hot_mixture_repeated_labels()
    test_one_hot_mixture_every_row_sums_to_one()
    test_one_hot_mixture_respects_custom_category_order()
    test_one_hot_mixture_rejects_unknown_category()
    test_one_hot_mixture_output_is_directly_usable_as_a_mixture_matrix()
    print("\nAll tests passed.")
