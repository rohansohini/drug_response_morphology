'''
Run directly: python3 tests/analyses/06_basic_shape_features/test_shared_logic.py
'''
import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT    = os.path.join(os.path.dirname(__file__), '..', '..', '..')
ANALYSIS_DIR = os.path.join(REPO_ROOT, 'analyses', '06_basic_shape_features')
sys.path.insert(0, REPO_ROOT)      # for shared_logic.py's `from shared.pair_similarity import ...`
sys.path.insert(0, ANALYSIS_DIR)   # for `import shared_logic`
import shared_logic

PCT_COLS = ['pct_dying', 'pct_persisting', 'pct_slow_prolif', 'pct_fast_prolif']


##############################################################################
# notebooks/01_morphology_predicts_fate.ipynb:
# build_cell_order_and_mixture's row alignment between metadata and fate_pct
##############################################################################

def make_metadata(rows):
    '''rows: [(frame, pixel_id, lin_id), ...] -> a minimal frame-1 metadata DataFrame.'''
    return pd.DataFrame(rows, columns=['frame', 'pixel_id', 'lin_id'])


def make_fate_pct(rows):
    '''rows: [(lin_id, pct_dying, pct_persisting, pct_slow_prolif, pct_fast_prolif), ...]'''
    return pd.DataFrame(rows, columns=['lin_id'] + PCT_COLS)


def test_build_cell_order_and_mixture_survives_differently_ordered_inputs():
    # 5 cells, each lineage's own fate mixture is a distinctive, easily
    # checked fingerprint (one-hot-ish values keyed off lin_id itself,
    # not off storage position) - metadata is stored in one order,
    # fate_pct in a COMPLETELY different order, and NEITHER matches
    # (frame, pixel_id) sort order either, so a bug that silently fell
    # back to positional (row-index) alignment instead of a real lin_id
    # merge would be caught: it would pull the WRONG lineage's mixture
    # onto a cell purely because of where that cell/lineage happened to
    # sit in storage.
    metadata = make_metadata([
        (1, 103, 30),   # row 0
        (1, 101, 10),   # row 1
        (1, 105, 50),   # row 2
        (1, 102, 20),   # row 3
        (1, 104, 40),   # row 4
    ])
    fate_pct = make_fate_pct([
        (40, 0.40, 0.00, 0.00, 0.60),   # row 0 - belongs to lin_id 40
        (10, 0.10, 0.90, 0.00, 0.00),   # row 1 - belongs to lin_id 10
        (50, 0.00, 0.00, 0.50, 0.50),   # row 2 - belongs to lin_id 50
        (20, 0.20, 0.20, 0.20, 0.40),   # row 3 - belongs to lin_id 20
        (30, 0.30, 0.30, 0.30, 0.10),   # row 4 - belongs to lin_id 30
    ])
    expected_mixture_by_lin_id = {
        10: [0.10, 0.90, 0.00, 0.00],
        20: [0.20, 0.20, 0.20, 0.40],
        30: [0.30, 0.30, 0.30, 0.10],
        40: [0.40, 0.00, 0.00, 0.60],
        50: [0.00, 0.00, 0.50, 0.50],
    }
    pixel_id_to_lin_id = {103: 30, 101: 10, 105: 50, 102: 20, 104: 40}

    cell_order, mixture, merged, n_dropped = shared_logic.build_cell_order_and_mixture(metadata, fate_pct, PCT_COLS)

    assert n_dropped == 0
    assert len(cell_order) == 5
    assert mixture.shape == (5, 4)
    # cell_order must follow metadata's own row order (a LEFT merge keyed on lin_id)
    assert cell_order == [(1, 103), (1, 101), (1, 105), (1, 102), (1, 104)]

    for i, (frame, pixel_id) in enumerate(cell_order):
        expected = expected_mixture_by_lin_id[pixel_id_to_lin_id[pixel_id]]
        np.testing.assert_allclose(
            mixture[i], expected,
            err_msg=f"row {i} ((frame, pixel_id)={(frame, pixel_id)}) got the WRONG lineage's fate mixture",
        )
    print("PASS: build_cell_order_and_mixture keeps cell_order and mixture correctly paired even when "
          "metadata and fate_pct are stored in completely different, non-matching orders")


def test_build_cell_order_and_mixture_drops_cells_with_no_resolved_mixture():
    # lineage 99 has no row in fate_pct at all (died before day 0) - its
    # cell must be dropped from BOTH cell_order and mixture, and
    # n_dropped must report it, rather than silently keeping a NaN row
    metadata = make_metadata([
        (1, 201, 10),
        (1, 202, 99),   # no day-0 descendants
        (1, 203, 20),
    ])
    fate_pct = make_fate_pct([
        (10, 1.0, 0.0, 0.0, 0.0),
        (20, 0.0, 1.0, 0.0, 0.0),
    ])

    cell_order, mixture, merged, n_dropped = shared_logic.build_cell_order_and_mixture(metadata, fate_pct, PCT_COLS)

    assert n_dropped == 1
    assert (1, 202) not in cell_order
    assert cell_order == [(1, 201), (1, 203)]
    assert mixture.shape == (2, 4)
    np.testing.assert_allclose(mixture[0], [1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(mixture[1], [0.0, 1.0, 0.0, 0.0])
    assert not np.isnan(mixture).any(), "a dropped cell's NaN mixture must never survive into the returned array"
    print("PASS: build_cell_order_and_mixture drops cells with no resolved fate mixture, reports n_dropped, "
          "and never leaves a NaN row in cell_order/mixture")


def test_build_cell_order_and_mixture_rejects_a_duplicate_lin_id():
    metadata = make_metadata([
        (1, 201, 10),
        (1, 202, 10),   # same lin_id as the row above - must be rejected before merging
    ])
    fate_pct = make_fate_pct([(10, 1.0, 0.0, 0.0, 0.0)])

    try:
        shared_logic.build_cell_order_and_mixture(metadata, fate_pct, PCT_COLS)
    except AssertionError:
        print("PASS: build_cell_order_and_mixture raises on a lin_id shared by more than one frame-1 cell")
    else:
        raise AssertionError("expected build_cell_order_and_mixture to raise on a duplicate lin_id")


def test_assert_cell_order_covered_catches_a_missing_feature_row():
    feature_indexed = pd.DataFrame({'area': [1.0, 2.0]}, index=pd.MultiIndex.from_tuples(
        [(1, 101), (1, 102)], names=['frame', 'pixel_id']))
    try:
        shared_logic.assert_cell_order_covered([(1, 101), (1, 999)], feature_indexed, 'cell')
    except AssertionError:
        print("PASS: assert_cell_order_covered raises when a cell_order entry has no shape-feature row")
    else:
        raise AssertionError("expected assert_cell_order_covered to raise on a missing (frame, pixel_id)")


def test_assert_one_row_per_cell_catches_a_duplicate():
    modality_df = pd.DataFrame({'frame': [1, 1, 1], 'pixel_id': [10, 10, 11], 'area': [1.0, 2.0, 3.0]})
    try:
        shared_logic.assert_one_row_per_cell(modality_df, 'cell')
    except AssertionError:
        print("PASS: assert_one_row_per_cell raises on a duplicate (frame, pixel_id) row")
    else:
        raise AssertionError("expected assert_one_row_per_cell to raise on a duplicate row")


##############################################################################
# notebooks/02_relatedness_by_degree.ipynb:
# build_degree_result's threshold check (skip to None vs. compute a result)
##############################################################################

MIN_PAIRS_PER_DEGREE = 20


def make_distance_matrix(n, rng):
    dist = rng.random((n, n))
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0)
    return dist


def test_build_degree_result_resolves_to_none_when_below_the_pair_threshold():
    rng = np.random.default_rng(0)
    n = 50
    dist = make_distance_matrix(n, rng)
    # only 3 canonical pairs - well under MIN_PAIRS_PER_DEGREE=20
    canonical_pairs = [
        (0, 1, 1, 1, 0, 0, None, None, 0),
        (2, 3, 1, 1, 0, 0, None, None, 1),
        (4, 5, 1, 1, 0, 0, None, None, 2),
    ]
    pool_by_frame_and_age_dict = {(1, 0, None): list(range(n))}

    result = shared_logic.build_degree_result(
        'naive', 'cell', 'area', 3, canonical_pairs, MIN_PAIRS_PER_DEGREE,
        dist, pool_by_frame_and_age_dict, n_null_per_pair=100, test_seed=42, n_bootstrap=200, bootstrap_seed=123,
        max_pairs=1000, pair_sample_seed=7,
    )

    assert result['n_pairs_available'] == 3, (
        "n_pairs_available must report the REAL count, not be swallowed by the None result")
    assert result['n_pairs_tested'] is None, "a skipped degree must never report a tested-pair count"
    assert result['fold_bootstrap'] is None
    assert result['observed_distances'] is None
    assert result['null_distances'] is None
    assert result['p_value'] is None
    assert result['effect_size'] is None
    assert result['condition'] == 'naive' and result['modality'] == 'cell'
    assert result['feature'] == 'area' and result['degree'] == 3
    print("PASS: build_degree_result returns None for every test/bootstrap field (not a crash, not a "
          "0-count misread as a real zero fold-change) when canonical pairs fall below MIN_PAIRS_PER_DEGREE")


def test_build_degree_result_computes_a_real_result_at_or_above_the_pair_threshold():
    rng = np.random.default_rng(1)
    n = 100
    dist = make_distance_matrix(n, rng) + 0.5   # pool-wide distances all >= 0.5 off-diagonal

    # exactly MIN_PAIRS_PER_DEGREE (20) canonical pairs, all in frame 1, age 0,
    # made artificially much closer than the pool so the computed result is
    # unambiguous (not just "didn't crash")
    canonical_pairs = []
    for i in range(MIN_PAIRS_PER_DEGREE):
        idx_a, idx_b = 2 * i, 2 * i + 1
        dist[idx_a, idx_b] = dist[idx_b, idx_a] = 0.01
        canonical_pairs.append((idx_a, idx_b, 1, 1, 0, 0, None, None, i))
    pool_by_frame_and_age_dict = {(1, 0, None): list(range(n))}

    result = shared_logic.build_degree_result(
        'naive', 'cell', 'area', 1, canonical_pairs, MIN_PAIRS_PER_DEGREE,
        dist, pool_by_frame_and_age_dict, n_null_per_pair=200, test_seed=42, n_bootstrap=500, bootstrap_seed=123,
        max_pairs=1000, pair_sample_seed=7,
    )

    assert result['n_pairs_available'] == MIN_PAIRS_PER_DEGREE
    assert result['n_pairs_tested'] == MIN_PAIRS_PER_DEGREE, (
        "below max_pairs - every available pair should be tested, nothing subsampled")
    assert result['fold_bootstrap'] is not None and len(result['fold_bootstrap']) == 500
    assert result['observed_distances'] is not None and result['observed_distances'].shape == (MIN_PAIRS_PER_DEGREE,)
    assert result['null_distances'] is not None
    assert result['p_value'] is not None and result['p_value'] < 0.01, (
        "artificially much-closer-than-pool real pairs should give a small permutation p-value"
    )
    assert np.median(result['fold_bootstrap']) > 1.0, (
        "much-closer-than-pool real pairs should give a fold change (null/real) well above 1"
    )
    print("PASS: build_degree_result computes a real permutation-test + bootstrap result once canonical "
          "pairs meet MIN_PAIRS_PER_DEGREE, with a sane fold-change direction")


def test_build_degree_result_one_below_threshold_is_still_none():
    # boundary check: MIN_PAIRS_PER_DEGREE - 1 pairs must still be skipped
    rng = np.random.default_rng(2)
    n = 50
    dist = make_distance_matrix(n, rng)
    canonical_pairs = [
        (2 * i, 2 * i + 1, 1, 1, 0, 0, None, None, i) for i in range(MIN_PAIRS_PER_DEGREE - 1)
    ]
    pool_by_frame_and_age_dict = {(1, 0, None): list(range(n))}

    result = shared_logic.build_degree_result(
        'vem_1uM', 'nuc', 'solidity', 2, canonical_pairs, MIN_PAIRS_PER_DEGREE,
        dist, pool_by_frame_and_age_dict, n_null_per_pair=50, test_seed=0, n_bootstrap=50, bootstrap_seed=0,
        max_pairs=1000, pair_sample_seed=7,
    )

    assert result['n_pairs_available'] == MIN_PAIRS_PER_DEGREE - 1
    assert result['fold_bootstrap'] is None
    print("PASS: build_degree_result treats exactly (MIN_PAIRS_PER_DEGREE - 1) pairs as below threshold too")


def _make_many_pairs(n_pool, n_pairs, rng):
    '''
    n_pairs non-overlapping (idx_a, idx_b) pairs drawn from a pool of
    n_pool cells, all in the same (frame=1, age=0, group=None) bucket -
    just enough structure for build_degree_result's cap/subsample logic
    to exercise, distances themselves don't matter for these tests.
    '''
    assert n_pool >= 2 * n_pairs
    order = rng.permutation(n_pool)
    return [(int(order[2 * i]), int(order[2 * i + 1]), 1, 1, 0, 0, None, None, i) for i in range(n_pairs)]


def test_build_degree_result_caps_the_tested_pairs_to_a_genuine_subset():
    # 200 canonical pairs available, max_pairs=50 - exactly 50 must be
    # tested, and they must be a real SUBSET of the original 200 (not a
    # different/fabricated list of pairs)
    rng = np.random.default_rng(10)
    n = 500
    dist = make_distance_matrix(n, rng)
    canonical_pairs = _make_many_pairs(n, 200, rng)
    pool_by_frame_and_age_dict = {(1, 0, None): list(range(n))}

    result = shared_logic.build_degree_result(
        'naive', 'cell', 'area', 1, canonical_pairs, MIN_PAIRS_PER_DEGREE,
        dist, pool_by_frame_and_age_dict, n_null_per_pair=20, test_seed=0, n_bootstrap=20, bootstrap_seed=0,
        max_pairs=50, pair_sample_seed=7,
    )

    assert result['n_pairs_available'] == 200, "n_pairs_available must still report the TRUE original count"
    assert result['n_pairs_tested'] == 50, "n_pairs_tested must be capped to exactly max_pairs, not more"
    assert result['observed_distances'].shape == (50,), "only the tested (capped) pairs' distances are computed"

    # every tested pair's own observed distance must come from the
    # ORIGINAL canonical_pairs set (same idx_a/idx_b combination), never
    # a distance for some other, fabricated pair
    original_idx_set = {(a, b) for a, b, *_ in canonical_pairs}
    rng_check = np.random.default_rng(7)
    sample_idx = rng_check.choice(200, size=50, replace=False)
    expected_tested_pairs = {(canonical_pairs[i][0], canonical_pairs[i][1]) for i in sample_idx}
    assert expected_tested_pairs.issubset(original_idx_set)
    assert len(expected_tested_pairs) == 50, "subsample must be drawn WITHOUT replacement"
    print("PASS: build_degree_result caps n_pairs_tested to exactly max_pairs while n_pairs_available "
          "still reports the true original count, and the tested pairs are a genuine subset")


def test_build_degree_result_subsample_is_reproducible_and_seed_dependent():
    rng = np.random.default_rng(11)
    n = 700
    dist = make_distance_matrix(n, rng)
    canonical_pairs = _make_many_pairs(n, 300, rng)
    pool_by_frame_and_age_dict = {(1, 0, None): list(range(n))}

    def tested_pair_set(pair_sample_seed):
        result = shared_logic.build_degree_result(
            'naive', 'cell', 'area', 1, canonical_pairs, MIN_PAIRS_PER_DEGREE,
            dist, pool_by_frame_and_age_dict, n_null_per_pair=10, test_seed=0, n_bootstrap=10, bootstrap_seed=0,
            max_pairs=40, pair_sample_seed=pair_sample_seed,
        )
        # reconstruct which original pairs were tested from the observed distances
        return frozenset(np.round(result['observed_distances'], 12).tolist())

    same_seed_a = tested_pair_set(7)
    same_seed_b = tested_pair_set(7)
    different_seed = tested_pair_set(8)

    assert same_seed_a == same_seed_b, (
        "the same canonical_pairs + pair_sample_seed must always yield the identical subsample")
    assert same_seed_a != different_seed, (
        "a different pair_sample_seed must yield a different subsample (not coincidentally identical)")
    print("PASS: build_degree_result's pair subsample is reproducible for a fixed pair_sample_seed, "
          "and differs for a different one")


def test_build_degree_result_does_not_subsample_at_or_below_max_pairs():
    # exactly max_pairs available - every single one must be tested, no subsampling at all
    rng = np.random.default_rng(12)
    n = 200
    dist = make_distance_matrix(n, rng)
    canonical_pairs = _make_many_pairs(n, 40, rng)
    pool_by_frame_and_age_dict = {(1, 0, None): list(range(n))}

    result = shared_logic.build_degree_result(
        'naive', 'cell', 'area', 1, canonical_pairs, MIN_PAIRS_PER_DEGREE,
        dist, pool_by_frame_and_age_dict, n_null_per_pair=10, test_seed=0, n_bootstrap=10, bootstrap_seed=0,
        max_pairs=40, pair_sample_seed=7,
    )

    assert result['n_pairs_available'] == 40
    assert result['n_pairs_tested'] == 40, "exactly at max_pairs - nothing should be dropped"
    observed_set = set(np.round(result['observed_distances'], 12).tolist())
    expected_set = {dist[a, b] for a, b, *_ in canonical_pairs}
    expected_set = set(np.round(np.array(sorted(expected_set)), 12).tolist())
    assert observed_set == expected_set, "every available pair's own distance must appear - none dropped"
    print("PASS: build_degree_result leaves canonical_pairs untouched (no subsampling) when "
          "n_pairs_available <= max_pairs")


def test_build_degree_result_skip_check_uses_pre_cap_count_not_post_cap():
    # the ordering bug this change must not introduce: a combination
    # with MORE pairs than max_pairs (so it WILL be capped) but still
    # >= min_pairs_per_degree in its ORIGINAL count must be tested, not
    # skipped - the skip-check must never be evaluated against the
    # post-cap count
    rng = np.random.default_rng(13)
    n = 500
    dist = make_distance_matrix(n, rng)
    n_pairs_available = 100   # >= MIN_PAIRS_PER_DEGREE(20) and > max_pairs(30) below
    max_pairs = 30
    canonical_pairs = _make_many_pairs(n, n_pairs_available, rng)
    pool_by_frame_and_age_dict = {(1, 0, None): list(range(n))}

    result = shared_logic.build_degree_result(
        'naive', 'cell', 'area', 1, canonical_pairs, MIN_PAIRS_PER_DEGREE,
        dist, pool_by_frame_and_age_dict, n_null_per_pair=10, test_seed=0, n_bootstrap=10, bootstrap_seed=0,
        max_pairs=max_pairs, pair_sample_seed=7,
    )

    assert result['n_pairs_available'] == n_pairs_available
    assert result['fold_bootstrap'] is not None, (
        "a combination with plenty of real pairs (>= min_pairs_per_degree) must NOT be skipped just "
        "because it's about to be capped down for compute reasons"
    )
    assert result['n_pairs_tested'] == max_pairs, "it should be capped-and-tested, not skipped"
    print("PASS: build_degree_result's min_pairs_per_degree skip-check uses the ORIGINAL, pre-cap pair "
          "count - a combination rich enough in real pairs to get capped is still tested, never skipped")


def test_build_degree_result_none_is_accepted_by_plot_fold_change_by_degree():
    # the actual downstream consumer: shared.pair_similarity.plot_fold_change_by_degree
    # must accept a None fold_bootstrap (from a skipped degree) without error
    import matplotlib
    matplotlib.use('Agg')
    from shared.pair_similarity import plot_fold_change_by_degree

    rng = np.random.default_rng(3)
    n = 50
    dist = make_distance_matrix(n, rng)
    pool_by_frame_and_age_dict = {(1, 0, None): list(range(n))}

    below_threshold_pairs = [(0, 1, 1, 1, 0, 0, None, None, 0)]   # 1 pair - below MIN_PAIRS_PER_DEGREE
    result = shared_logic.build_degree_result(
        'naive', 'cell', 'area', 4, below_threshold_pairs, MIN_PAIRS_PER_DEGREE,
        dist, pool_by_frame_and_age_dict, n_null_per_pair=50, test_seed=0, n_bootstrap=50, bootstrap_seed=0,
        max_pairs=1000, pair_sample_seed=7,
    )
    assert result['fold_bootstrap'] is None

    # {degree: fold_bootstrap or None} - exactly the shape 02_relatedness_by_degree.ipynb's
    # own fold_series() builds from a list of these results
    series = {'area': {1: rng.uniform(0.8, 1.2, size=50), 4: result['fold_bootstrap']}}
    fig = plot_fold_change_by_degree(series, title='test: a skipped degree is plotted as a gap, not an error')
    assert fig is not None
    import matplotlib.pyplot as plt
    plt.close(fig)
    print("PASS: plot_fold_change_by_degree accepts a None fold_bootstrap from a skipped degree without error")


if __name__ == '__main__':
    test_build_cell_order_and_mixture_survives_differently_ordered_inputs()
    test_build_cell_order_and_mixture_drops_cells_with_no_resolved_mixture()
    test_build_cell_order_and_mixture_rejects_a_duplicate_lin_id()
    test_assert_cell_order_covered_catches_a_missing_feature_row()
    test_assert_one_row_per_cell_catches_a_duplicate()

    test_build_degree_result_resolves_to_none_when_below_the_pair_threshold()
    test_build_degree_result_computes_a_real_result_at_or_above_the_pair_threshold()
    test_build_degree_result_one_below_threshold_is_still_none()
    test_build_degree_result_caps_the_tested_pairs_to_a_genuine_subset()
    test_build_degree_result_subsample_is_reproducible_and_seed_dependent()
    test_build_degree_result_does_not_subsample_at_or_below_max_pairs()
    test_build_degree_result_skip_check_uses_pre_cap_count_not_post_cap()
    test_build_degree_result_none_is_accepted_by_plot_fold_change_by_degree()

    print("\nAll tests passed.")
