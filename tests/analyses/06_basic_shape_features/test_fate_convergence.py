'''
Run directly: python3 tests/analyses/06_basic_shape_features/test_fate_convergence.py
'''
import os
import sys

import numpy as np

REPO_ROOT    = os.path.join(os.path.dirname(__file__), '..', '..', '..')
ANALYSIS_DIR = os.path.join(REPO_ROOT, 'analyses', '06_basic_shape_features')
sys.path.insert(0, REPO_ROOT)      # for shared_logic.py's `from shared.pair_similarity import ...`
sys.path.insert(0, ANALYSIS_DIR)   # for `import shared_logic`
import shared_logic


##############################################################################
# sample_cross_lineage_fate_pairs
##############################################################################

def test_sample_cross_lineage_fate_pairs_excludes_same_lineage_and_finds_every_true_pair():
    # 6 cells, 3 lineages (2 cells each), 2 fates - every one of the 15
    # possible pairs' own (same/diff lineage, same/diff fate) combination
    # is known by hand, so the true same_fate/diff_fate/excluded sets can
    # be checked exactly, not just "some pairs came back"
    idx_list    = [0, 1, 2, 3, 4, 5]
    lin_id_list = [10, 10, 20, 20, 30, 30]
    fate_list   = ['dying', 'persisting', 'dying', 'persisting', 'dying', 'persisting']

    buckets = shared_logic.sample_cross_lineage_fate_pairs(
        idx_list, lin_id_list, fate_list, n_target_per_bucket=100, seed=0, max_draws_factor=500)

    same_fate_found = {frozenset(p) for p in buckets['same_fate']}
    diff_fate_found = {frozenset(p) for p in buckets['diff_fate']}

    expected_same_fate = {frozenset(p) for p in [(0, 2), (0, 4), (1, 3), (1, 5), (2, 4), (3, 5)]}
    expected_diff_fate = {frozenset(p) for p in [(0, 3), (0, 5), (1, 2), (1, 4), (2, 5), (3, 4)]}
    excluded_same_lineage = {frozenset(p) for p in [(0, 1), (2, 3), (4, 5)]}

    assert same_fate_found == expected_same_fate, (
        f"expected every true same-fate cross-lineage pair, got {same_fate_found}")
    assert diff_fate_found == expected_diff_fate, (
        f"expected every true different-fate cross-lineage pair, got {diff_fate_found}")
    assert not (same_fate_found | diff_fate_found) & excluded_same_lineage, (
        "a same-lineage pair (0,1)/(2,3)/(4,5) must never appear in either bucket"
    )
    print("PASS: sample_cross_lineage_fate_pairs excludes every same-lineage pair and finds exactly "
          "the true same-fate/different-fate cross-lineage pairs on a fully-enumerable population")


def test_sample_cross_lineage_fate_pairs_caps_and_is_reproducible():
    # 10 lineages x 2 fates x 3 cells each = 60 cells - far more true
    # cross-lineage pairs than the requested cap, so this exercises the
    # cap itself (not exhaustive enumeration like the test above)
    rng = np.random.default_rng(1)
    idx_list, lin_id_list, fate_list = [], [], []
    idx = 0
    for lin_id in range(10):
        for fate in ('dying', 'persisting'):
            for _ in range(3):
                idx_list.append(idx)
                lin_id_list.append(lin_id)
                fate_list.append(fate)
                idx += 1

    def run(seed):
        return shared_logic.sample_cross_lineage_fate_pairs(
            idx_list, lin_id_list, fate_list, n_target_per_bucket=5, seed=seed, max_draws_factor=50)

    result_a = run(42)
    result_b = run(42)
    result_c = run(43)

    for bucket_name in ('same_fate', 'diff_fate'):
        assert len(result_a[bucket_name]) == 5, f"{bucket_name} bucket must be capped at exactly 5"
        for idx_a, idx_b in result_a[bucket_name]:
            assert lin_id_list[idx_a] != lin_id_list[idx_b], "a capped bucket must still never contain a same-lineage pair"
            is_same_fate = fate_list[idx_a] == fate_list[idx_b]
            assert is_same_fate == (bucket_name == 'same_fate'), f"pair landed in the wrong bucket: {(idx_a, idx_b)}"
        assert result_a[bucket_name] == result_b[bucket_name], "the same seed must give the identical capped sample"
        assert result_a[bucket_name] != result_c[bucket_name], "a different seed should give a different capped sample"
    print("PASS: sample_cross_lineage_fate_pairs caps each bucket at n_target_per_bucket, stays "
          "cross-lineage and fate-correct under capping, and is reproducible per seed")


def test_sample_cross_lineage_fate_pairs_handles_a_degenerate_single_lineage_population():
    # every cell shares one lineage - there is no possible cross-lineage
    # pair at all, so both buckets must come back empty (not hang
    # retrying forever) - this is exactly what max_draws_factor guards against
    idx_list    = [0, 1, 2, 3]
    lin_id_list = [99, 99, 99, 99]
    fate_list   = ['dying', 'persisting', 'dying', 'persisting']

    buckets = shared_logic.sample_cross_lineage_fate_pairs(
        idx_list, lin_id_list, fate_list, n_target_per_bucket=10, seed=0, max_draws_factor=20)

    assert buckets['same_fate'] == [] and buckets['diff_fate'] == [], (
        "a single-lineage population has no cross-lineage pairs at all - both buckets must be empty"
    )
    print("PASS: sample_cross_lineage_fate_pairs returns empty buckets (not an infinite loop) for a "
          "population with no possible cross-lineage pair")


def test_sample_cross_lineage_fate_pairs_rejects_mismatched_input_lengths():
    try:
        shared_logic.sample_cross_lineage_fate_pairs([0, 1], [10], ['dying', 'persisting'], n_target_per_bucket=5, seed=0)
    except AssertionError:
        print("PASS: sample_cross_lineage_fate_pairs raises on mismatched idx_list/lin_id_list/fate_list lengths")
    else:
        raise AssertionError("expected sample_cross_lineage_fate_pairs to raise on mismatched input lengths")


##############################################################################
# build_fate_canonical_pairs
##############################################################################

def test_build_fate_canonical_pairs_shape_and_group_is_always_none():
    idx_pairs = [(0, 2), (1, 3)]
    age_by_idx = {0: 0, 1: 2, 2: 1, 3: 0}
    lin_id_by_idx = {0: 10, 1: 10, 2: 20, 3: 30}

    pairs = shared_logic.build_fate_canonical_pairs(idx_pairs, frame=5, age_by_idx=age_by_idx, lin_id_by_idx=lin_id_by_idx)

    assert pairs[0] == (0, 2, 5, 5, 0, 1, None, None, '10_20'), pairs[0]
    assert pairs[1] == (1, 3, 5, 5, 2, 0, None, None, '10_30'), pairs[1]
    print("PASS: build_fate_canonical_pairs tags both frame slots with the given frame, carries each "
          "side's own age, and always leaves group_a/group_b as None")


def test_build_fate_canonical_pairs_cluster_id_is_symmetric_in_lineage_order():
    age_by_idx = {0: 0, 1: 0}
    lin_id_by_idx_1 = {0: 7, 1: 42}
    lin_id_by_idx_2 = {0: 42, 1: 7}

    pairs_1 = shared_logic.build_fate_canonical_pairs([(0, 1)], frame=1, age_by_idx=age_by_idx, lin_id_by_idx=lin_id_by_idx_1)
    pairs_2 = shared_logic.build_fate_canonical_pairs([(0, 1)], frame=1, age_by_idx=age_by_idx, lin_id_by_idx=lin_id_by_idx_2)

    assert pairs_1[0][-1] == pairs_2[0][-1] == '7_42', (
        "cluster_id must be the same regardless of which side of the pair holds which lineage"
    )
    print("PASS: build_fate_canonical_pairs' cluster_id is symmetric in (lin_id_a, lin_id_b) order")


##############################################################################
# build_frame_fate_result
##############################################################################

def test_build_frame_fate_result_tags_frame_and_pair_type_reusing_build_degree_result():
    rng = np.random.default_rng(2)
    n = 100
    dist = rng.random((n, n))
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0)

    min_pairs = 20
    canonical_pairs = [(2 * i, 2 * i + 1, 7, 7, 0, 0, None, None, f'{i}_{i + 1}') for i in range(min_pairs)]
    pool_by_frame_and_age_dict = {(7, 0, None): list(range(n))}

    result = shared_logic.build_frame_fate_result(
        'naive', 'cell', 'area', frame=7, pair_type='same_fate', canonical_pairs=canonical_pairs,
        min_pairs_per_frame=min_pairs, dist_matrix=dist, pool_by_frame_and_age_dict=pool_by_frame_and_age_dict,
        n_null_per_pair=50, test_seed=0, n_bootstrap=50, bootstrap_seed=0, max_pairs=1000, pair_sample_seed=7,
    )

    assert result['frame'] == 7 and 'degree' not in result, "build_frame_fate_result must rename 'degree' to 'frame'"
    assert result['pair_type'] == 'same_fate'
    assert result['condition'] == 'naive' and result['modality'] == 'cell' and result['feature'] == 'area'
    assert result['n_pairs_available'] == min_pairs
    assert result['fold_bootstrap'] is not None and len(result['fold_bootstrap']) == 50
    print("PASS: build_frame_fate_result reuses build_degree_result's own logic unchanged, renaming "
          "'degree' to 'frame' and adding 'pair_type'")


def test_build_frame_fate_result_skips_below_min_pairs_per_frame_same_as_build_degree_result():
    dist = np.zeros((10, 10))
    canonical_pairs = [(0, 1, 7, 7, 0, 0, None, None, '0_1')]   # 1 pair, well under any reasonable floor
    pool_by_frame_and_age_dict = {(7, 0, None): list(range(10))}

    result = shared_logic.build_frame_fate_result(
        'vem_1uM', 'nuc', 'solidity', frame=3, pair_type='diff_fate', canonical_pairs=canonical_pairs,
        min_pairs_per_frame=20, dist_matrix=dist, pool_by_frame_and_age_dict=pool_by_frame_and_age_dict,
        n_null_per_pair=10, test_seed=0, n_bootstrap=10, bootstrap_seed=0, max_pairs=1000, pair_sample_seed=7,
    )

    assert result['fold_bootstrap'] is None
    assert result['frame'] == 3 and result['pair_type'] == 'diff_fate'
    print("PASS: build_frame_fate_result skips (fold_bootstrap=None) below min_pairs_per_frame, same as build_degree_result")


if __name__ == '__main__':
    test_sample_cross_lineage_fate_pairs_excludes_same_lineage_and_finds_every_true_pair()
    test_sample_cross_lineage_fate_pairs_caps_and_is_reproducible()
    test_sample_cross_lineage_fate_pairs_handles_a_degenerate_single_lineage_population()
    test_sample_cross_lineage_fate_pairs_rejects_mismatched_input_lengths()

    test_build_fate_canonical_pairs_shape_and_group_is_always_none()
    test_build_fate_canonical_pairs_cluster_id_is_symmetric_in_lineage_order()

    test_build_frame_fate_result_tags_frame_and_pair_type_reusing_build_degree_result()
    test_build_frame_fate_result_skips_below_min_pairs_per_frame_same_as_build_degree_result()

    print("\nAll tests passed.")
