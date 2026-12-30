'''
Run directly: python3 tests/shared/test_pair_similarity.py
'''
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from shared.pair_similarity import (
    pair_distance_permutation_test, bootstrap_cluster_effect_size, bootstrap_fold_change,
    plot_pair_similarity_test, plot_fold_change_bars, plot_fold_change_by_degree,
)


def make_distance_matrix(n, rng):
    dist = rng.random((n, n))
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0)
    return dist


def test_real_pairs_much_closer_than_pool_give_a_small_p_value():
    rng = np.random.default_rng(0)
    n = 50
    dist = make_distance_matrix(n, rng) + 0.5   # pool-wide distances are all >= 0.5 (off-diagonal)
    # make a handful of pairs artificially very close (near 0) - "sisters" - all in frame 1, age 0 (just born)
    canonical_pairs = [(0, 1, 1, 1, 0, 0, None, None, 0), (2, 3, 1, 1, 0, 0, None, None, 1), (4, 5, 1, 1, 0, 0, None, None, 2), (6, 7, 1, 1, 0, 0, None, None, 3)]
    for idx_a, idx_b, *_ in canonical_pairs:
        dist[idx_a, idx_b] = dist[idx_b, idx_a] = 0.01
    pool_by_frame_and_age_dict = {(1, 0, None): list(range(n))}

    observed_distances, null_distances, p_value, effect_size = pair_distance_permutation_test(
        dist, canonical_pairs, pool_by_frame_and_age_dict, n_null_per_pair=500, seed=1,
    )

    assert observed_distances.shape == (4,)
    assert (observed_distances < 0.05).all()
    assert p_value < 0.05, f"expected a small p-value for much-closer-than-random pairs, got {p_value}"
    assert effect_size > 0.99, (
        f"expected an effect size near +1 (real pairs almost always closer than random), got {effect_size}"
    )
    print("PASS: real pairs that are much closer than the pool give a small p-value and an effect size near +1")


def test_real_pairs_much_farther_than_pool_give_a_large_p_value():
    rng = np.random.default_rng(0)
    n = 50
    dist = make_distance_matrix(n, rng) * 0.1   # pool-wide distances are small
    canonical_pairs = [(0, 1, 1, 1, 0, 0, None, None, 0), (2, 3, 1, 1, 0, 0, None, None, 1), (4, 5, 1, 1, 0, 0, None, None, 2), (6, 7, 1, 1, 0, 0, None, None, 3)]
    for idx_a, idx_b, *_ in canonical_pairs:
        dist[idx_a, idx_b] = dist[idx_b, idx_a] = 5.0   # artificially far apart
    pool_by_frame_and_age_dict = {(1, 0, None): list(range(n))}

    observed_distances, null_distances, p_value, effect_size = pair_distance_permutation_test(
        dist, canonical_pairs, pool_by_frame_and_age_dict, n_null_per_pair=500, seed=1,
    )

    assert (observed_distances > 4.0).all()
    assert p_value > 0.95, f"expected p-value near 1 for much-farther-than-random pairs, got {p_value}"
    assert effect_size < -0.99, (
        f"expected an effect size near -1 (real pairs almost always farther than random), got {effect_size}"
    )
    print("PASS: real pairs that are much farther apart than the pool give a large p-value and an effect size near -1")


def test_null_never_includes_a_self_pair_zero_distance():
    # regression test: a and b are drawn independently with replacement,
    # so some draws would otherwise accidentally pick the same index
    # twice (distance 0 on the diagonal) and silently bias the null
    # downward - with a small pool this would happen often if not guarded
    rng = np.random.default_rng(0)
    n = 4   # small pool -> frequent collisions if unguarded
    dist = make_distance_matrix(n, rng) + 1.0   # every off-diagonal distance >= 1.0
    np.fill_diagonal(dist, 0.0)
    pool_by_frame_and_age_dict = {(1, 0, None): list(range(n))}

    _, null_distances, _, _ = pair_distance_permutation_test(
        dist, [(0, 1, 1, 1, 0, 0, None, None, 0)], pool_by_frame_and_age_dict, n_null_per_pair=500, seed=2,
    )

    assert (null_distances >= 1.0).all(), (
        "a null sample's distance dropped below the smallest real off-diagonal distance - "
        "a self-pair (distance 0) was likely included instead of being redrawn"
    )
    print("PASS: the null never silently includes a zero-distance self-pair, even with a tiny pool")


def test_null_is_frame_matched_not_pooled_across_all_frames():
    # regression test for the time/field-of-view confound: frame 1's
    # cells are all clustered tightly together, frame 2's are spread far
    # apart - a real pair living in frame 1 must draw its null ONLY from
    # frame 1 (tight distances), never from frame 2 (loose distances),
    # and vice versa - a frame-agnostic pooled null would mix the two.
    # Every cell here is age 0, so this isolates the FRAME axis only.
    n = 20
    dist = np.zeros((2 * n, 2 * n))
    # frame-1 cells: indices 0..n-1, all within 0.0-0.1 of each other
    rng = np.random.default_rng(0)
    for i in range(n):
        for j in range(n):
            if i != j:
                dist[i, j] = 0.05 + rng.random() * 0.01
    # frame-2 cells: indices n..2n-1, all within 9.0-10.0 of each other
    for i in range(n, 2 * n):
        for j in range(n, 2 * n):
            if i != j:
                dist[i, j] = 9.0 + rng.random() * 0.5
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0)

    pool_by_frame_and_age_dict = {(1, 0, None): list(range(n)), (2, 0, None): list(range(n, 2 * n))}

    # one real pair entirely within frame 1
    frame1_pair = [(0, 1, 1, 1, 0, 0, None, None, 0)]
    _, null_frame1, _, _ = pair_distance_permutation_test(dist, frame1_pair, pool_by_frame_and_age_dict, n_null_per_pair=200, seed=3)
    assert null_frame1.max() < 1.0, f"frame-1 pair's null must be drawn only from frame 1's tight distances, got max {null_frame1.max()}"

    # one real pair entirely within frame 2
    frame2_pair = [(n, n + 1, 2, 2, 0, 0, None, None, 0)]
    _, null_frame2, _, _ = pair_distance_permutation_test(dist, frame2_pair, pool_by_frame_and_age_dict, n_null_per_pair=200, seed=3)
    assert null_frame2.min() > 1.0, f"frame-2 pair's null must be drawn only from frame 2's loose distances, got min {null_frame2.min()}"

    print("PASS: the null is frame-matched to each real pair's own frame(s), not pooled across the whole window")


def test_null_is_age_matched_not_pooled_across_all_ages_within_a_frame():
    # regression test for the age-since-division confound: age-0 cells
    # (just divided) within frame 1 are all clustered tightly together,
    # age-5 cells (same frame, but divided 5 frames ago) are spread far
    # apart - a real pair that's age 0 must draw its null ONLY from the
    # age-0 pool, never the age-5 pool, even though both live in frame 1.
    # Without age-matching, a null pooled from "everyone in frame 1"
    # would mix the two, and an age-synchronized real pair (e.g. two
    # sisters, both age 0 right at their shared division) could look
    # artificially close to a null that includes older, more spread-out
    # cells - a spurious "relatedness" signal with no real lineage
    # similarity behind it at all.
    n = 20
    dist = np.zeros((2 * n, 2 * n))
    rng = np.random.default_rng(0)
    # age-0 cells: indices 0..n-1, all within 0.0-0.1 of each other
    for i in range(n):
        for j in range(n):
            if i != j:
                dist[i, j] = 0.05 + rng.random() * 0.01
    # age-5 cells: indices n..2n-1, all within 9.0-10.0 of each other
    for i in range(n, 2 * n):
        for j in range(n, 2 * n):
            if i != j:
                dist[i, j] = 9.0 + rng.random() * 0.5
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0)

    pool_by_frame_and_age_dict = {(1, 0, None): list(range(n)), (1, 5, None): list(range(n, 2 * n))}

    # one real pair that's age 0 (just divided) in frame 1
    age0_pair = [(0, 1, 1, 1, 0, 0, None, None, 0)]
    _, null_age0, _, _ = pair_distance_permutation_test(dist, age0_pair, pool_by_frame_and_age_dict, n_null_per_pair=200, seed=3)
    assert null_age0.max() < 1.0, f"age-0 pair's null must be drawn only from the age-0 pool's tight distances, got max {null_age0.max()}"

    # one real pair that's age 5 in the SAME frame
    age5_pair = [(n, n + 1, 1, 1, 5, 5, None, None, 0)]
    _, null_age5, _, _ = pair_distance_permutation_test(dist, age5_pair, pool_by_frame_and_age_dict, n_null_per_pair=200, seed=3)
    assert null_age5.min() > 1.0, f"age-5 pair's null must be drawn only from the age-5 pool's loose distances, got min {null_age5.min()}"

    print("PASS: the null is age-matched within a shared frame, not pooled across every age-since-division")


def test_null_is_group_matched_not_pooled_across_all_groups_within_a_frame_and_age():
    # regression test for a fate-class (e.g. m_label) confound, the same
    # shape as the age confound above: group-'A' cells are all clustered
    # tightly together, group-'B' cells (same frame, same age) are spread
    # far apart - a real pair whose own group is 'A' must draw its null
    # ONLY from group 'A', never group 'B', even though both share a
    # frame and age. Without group-matching, a null pooled from "everyone
    # in this frame and age" would mix the two, and - since a category
    # like m_label is inherited along a lineage (siblings are likelier to
    # share one than two random cells are) - a real pair that happens to
    # share a fate with no real morphological inheritance at all could
    # still look artificially close to (or far from) a group-mixed null.
    n = 20
    dist = np.zeros((2 * n, 2 * n))
    rng = np.random.default_rng(0)
    # group-A cells: indices 0..n-1, all within 0.0-0.1 of each other
    for i in range(n):
        for j in range(n):
            if i != j:
                dist[i, j] = 0.05 + rng.random() * 0.01
    # group-B cells: indices n..2n-1, all within 9.0-10.0 of each other
    for i in range(n, 2 * n):
        for j in range(n, 2 * n):
            if i != j:
                dist[i, j] = 9.0 + rng.random() * 0.5
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0)

    pool_by_frame_and_age_dict = {(1, 0, 'A'): list(range(n)), (1, 0, 'B'): list(range(n, 2 * n))}

    # one real pair entirely within group A (same frame and age as group B)
    group_a_pair = [(0, 1, 1, 1, 0, 0, 'A', 'A', 0)]
    _, null_a, _, _ = pair_distance_permutation_test(dist, group_a_pair, pool_by_frame_and_age_dict, n_null_per_pair=200, seed=3)
    assert null_a.max() < 1.0, f"group-A pair's null must be drawn only from group A's tight distances, got max {null_a.max()}"

    # one real pair entirely within group B
    group_b_pair = [(n, n + 1, 1, 1, 0, 0, 'B', 'B', 0)]
    _, null_b, _, _ = pair_distance_permutation_test(dist, group_b_pair, pool_by_frame_and_age_dict, n_null_per_pair=200, seed=3)
    assert null_b.min() > 1.0, f"group-B pair's null must be drawn only from group B's loose distances, got min {null_b.min()}"

    print("PASS: the null is group-matched (e.g. by m_label) within a shared frame and age, not pooled across every group")


def test_draw_matched_null_raises_clearly_on_a_one_cell_self_bucket():
    # a real pair whose own bucket (frame, age, group) has only ONE
    # CAJAL-embedded cell in it can never draw a valid null partner from
    # that SAME bucket - every draw would be the pair's own cell,
    # colliding forever rather than resolving. This must raise clearly,
    # not hang.
    n = 10
    rng = np.random.default_rng(0)
    dist = make_distance_matrix(n, rng) + 1.0
    pool_by_frame_and_age_dict = {(1, 0, 'rare'): [0]}   # only 1 cell in this bucket
    pair = [(0, 1, 1, 1, 0, 0, 'rare', 'rare', 0)]
    try:
        pair_distance_permutation_test(dist, pair, pool_by_frame_and_age_dict, n_null_per_pair=10, seed=1)
    except AssertionError as e:
        assert 'only 1' in str(e)
        print("PASS: a one-cell self-matched bucket raises clearly instead of looping forever")
        return
    raise AssertionError("expected pair_distance_permutation_test to raise on a one-cell self-matched bucket")


def test_bootstrap_cluster_effect_size_ci_excludes_zero_for_a_real_effect():
    rng = np.random.default_rng(0)
    n = 100
    dist = make_distance_matrix(n, rng) + 1.0
    canonical_pairs = []
    idx = 0
    for lin_id in range(20):
        dist[idx, idx + 1] = dist[idx + 1, idx] = 0.1 + rng.random() * 0.05
        canonical_pairs.append((idx, idx + 1, 1, 1, 0, 0, None, None, lin_id))
        idx += 2
    pool_by_frame_and_age_dict = {(1, 0, None): list(range(n))}

    effect_sizes = bootstrap_cluster_effect_size(dist, canonical_pairs, pool_by_frame_and_age_dict, n_null_per_pair=50, n_bootstrap=500, seed=1)
    ci_low, ci_high = np.percentile(effect_sizes, [2.5, 97.5])
    assert ci_low > 0, f"expected a bootstrap CI entirely above 0 for a clear real effect, got [{ci_low}, {ci_high}]"
    print("PASS: bootstrap_cluster_effect_size gives a CI excluding 0 for a clear real effect")


def test_bootstrap_cluster_effect_size_ci_includes_zero_for_no_effect():
    rng = np.random.default_rng(0)
    n = 100
    dist = make_distance_matrix(n, rng) + 1.0   # no artificial closeness injected anywhere
    canonical_pairs = [(2 * i, 2 * i + 1, 1, 1, 0, 0, None, None, i) for i in range(20)]
    pool_by_frame_and_age_dict = {(1, 0, None): list(range(n))}

    effect_sizes = bootstrap_cluster_effect_size(dist, canonical_pairs, pool_by_frame_and_age_dict, n_null_per_pair=50, n_bootstrap=500, seed=1)
    ci_low, ci_high = np.percentile(effect_sizes, [2.5, 97.5])
    assert ci_low < 0 < ci_high, f"expected a bootstrap CI spanning 0 when there's no real effect, got [{ci_low}, {ci_high}]"
    print("PASS: bootstrap_cluster_effect_size gives a CI spanning 0 when there's no real effect")


def test_bootstrap_cluster_effect_size_is_more_variable_when_pairs_cluster_in_fewer_lineages():
    # 20 pairs total, either as 20 independent lineages (1 pair each, its
    # own independently-drawn distance) or as 4 lineages of 5 pairs each
    # - WITHIN a "few lineages" group, all 5 pairs share the exact SAME
    # (independently-drawn, per-lineage) distance, so there are really
    # only 4 independent pieces of information there, just each repeated
    # 5 times. Resampling by lin_id should correctly reflect that (an
    # effective sample size of 4, not 20), giving a noticeably WIDER
    # bootstrap spread than the 20-independent-lineages case - confirming
    # resampling actually groups by lin_id rather than treating every
    # pair as independently resample-able (which would show similar
    # variability in both cases, since both have 20 raw pairs).
    n_pairs = 20
    n = 2 * n_pairs
    pool_by_frame_and_age_dict = {(1, 0, None): list(range(n))}

    rng = np.random.default_rng(0)
    dist_many = make_distance_matrix(n, rng) + 2.0
    pairs_many = []
    for i in range(n_pairs):
        d = 1.0 + rng.normal(0, 0.3)
        dist_many[2 * i, 2 * i + 1] = dist_many[2 * i + 1, 2 * i] = d
        pairs_many.append((2 * i, 2 * i + 1, 1, 1, 0, 0, None, None, i))

    rng = np.random.default_rng(0)
    dist_few = make_distance_matrix(n, rng) + 2.0
    pairs_few = []
    rng_lineage = np.random.default_rng(1)
    n_lineages_few = 4
    pairs_per_lineage = n_pairs // n_lineages_few
    for lin_id in range(n_lineages_few):
        d = 1.0 + rng_lineage.normal(0, 0.3)
        for k in range(pairs_per_lineage):
            i = lin_id * pairs_per_lineage + k
            dist_few[2 * i, 2 * i + 1] = dist_few[2 * i + 1, 2 * i] = d
            pairs_few.append((2 * i, 2 * i + 1, 1, 1, 0, 0, None, None, lin_id))

    es_many = bootstrap_cluster_effect_size(dist_many, pairs_many, pool_by_frame_and_age_dict, n_null_per_pair=50, n_bootstrap=1000, seed=5)
    es_few = bootstrap_cluster_effect_size(dist_few, pairs_few, pool_by_frame_and_age_dict, n_null_per_pair=50, n_bootstrap=1000, seed=5)

    assert es_few.std() > es_many.std() * 1.3, (
        f"expected notably MORE bootstrap variability when the same 20 pairs are clustered into just "
        f"4 lineages (std={es_few.std():.4f}) than when spread across 20 independent lineages "
        f"(std={es_many.std():.4f}) - resampling should be grouping by lin_id (effective sample size "
        f"4, not 20), not treating every pair as independently resample-able"
    )
    print("PASS: bootstrap_cluster_effect_size is more variable when the same pairs cluster into fewer lineages")


def test_plot_pair_similarity_test_runs_with_multiple_markers():
    rng = np.random.default_rng(0)
    fig = plot_pair_similarity_test({
        'sisters': (rng.normal(0.3, 0.05, 40), rng.normal(0.5, 0.1, 1000), 0.01),
        'cousins': (rng.normal(0.45, 0.05, 30), rng.normal(0.55, 0.1, 800), 0.2),
    }, title='test')
    assert fig is not None
    print("PASS: plot_pair_similarity_test runs without error with multiple observed distributions")


def test_plot_pair_similarity_test_draws_one_violin_pair_per_group_with_no_legend():
    # regression test: this used to overlay alpha-blended histograms on
    # one shared x-axis, which becomes hard to read once there are 2-3
    # distributions all piled on top of each other - now each group gets
    # its OWN null + real violin pair (the null is frame-matched per
    # group now, so sisters and cousins no longer share one null the way
    # they used to), with the p-value in the real violin's own x-tick
    # label rather than a legend (so there's no floating UI element left
    # that could ever overlap anything)
    rng = np.random.default_rng(0)
    fig = plot_pair_similarity_test({
        'sisters': (rng.normal(0.3, 0.05, 40), rng.normal(0.5, 0.1, 1000), 0.0083),
        'cousins': (rng.normal(0.45, 0.05, 30), rng.normal(0.55, 0.1, 800), 0.2),
    }, title='test')
    ax = fig.axes[0]

    # matplotlib's violinplot draws each violin body as its own PolyCollection
    # (a FillBetweenPolyCollection, a subclass of it)
    from matplotlib.collections import PolyCollection
    violin_bodies = [c for c in ax.collections if isinstance(c, PolyCollection)]
    assert len(violin_bodies) == 4, f"expected 4 violins (null/sisters, sisters, null/cousins, cousins), got {len(violin_bodies)}"

    tick_labels = [t.get_text() for t in ax.get_xticklabels()]
    assert sum('null' in l for l in tick_labels) == 2, "expected one null violin per group, not one shared null"
    assert any('sisters' in l and '0.0083' in l for l in tick_labels)
    assert any('cousins' in l and '0.2' in l for l in tick_labels)

    assert ax.get_legend() is None, "a per-violin x-tick label replaces the legend entirely - there should be none"

    print("PASS: plot_pair_similarity_test draws its own null+real violin pair per group, no legend")


def test_bootstrap_fold_change_near_one_for_no_effect():
    rng = np.random.default_rng(0)
    n = 100
    dist = make_distance_matrix(n, rng) + 1.0   # no artificial closeness injected anywhere
    canonical_pairs = [(2 * i, 2 * i + 1, 1, 1, 0, 0, None, None, i) for i in range(20)]
    pool_by_frame_and_age_dict = {(1, 0, None): list(range(n))}

    fold_changes = bootstrap_fold_change(dist, canonical_pairs, pool_by_frame_and_age_dict, n_null_per_pair=50, n_bootstrap=500, seed=1)
    ci_low, ci_high = np.percentile(fold_changes, [2.5, 97.5])
    assert ci_low < 1.0 < ci_high, f"expected a bootstrap CI spanning 1 when there's no real effect, got [{ci_low}, {ci_high}]"
    print("PASS: bootstrap_fold_change gives a CI spanning 1 when there's no real effect")


def test_bootstrap_fold_change_above_one_for_a_real_effect():
    rng = np.random.default_rng(0)
    n = 100
    dist = make_distance_matrix(n, rng) + 1.0
    canonical_pairs = []
    idx = 0
    for lin_id in range(20):
        dist[idx, idx + 1] = dist[idx + 1, idx] = 0.1 + rng.random() * 0.05   # real pairs much closer than the pool
        canonical_pairs.append((idx, idx + 1, 1, 1, 0, 0, None, None, lin_id))
        idx += 2
    pool_by_frame_and_age_dict = {(1, 0, None): list(range(n))}

    fold_changes = bootstrap_fold_change(dist, canonical_pairs, pool_by_frame_and_age_dict, n_null_per_pair=50, n_bootstrap=500, seed=1)
    ci_low, ci_high = np.percentile(fold_changes, [2.5, 97.5])
    assert ci_low > 1.0, f"expected a bootstrap CI entirely above 1 for a clear real effect, got [{ci_low}, {ci_high}]"
    print("PASS: bootstrap_fold_change gives a CI entirely above 1 for a clear real effect")


def test_bootstrap_fold_change_is_more_variable_when_pairs_cluster_in_fewer_lineages():
    # same logic as bootstrap_cluster_effect_size's own version of this
    # test: 20 pairs total, either 20 independent lineages (1 pair each)
    # or 4 lineages of 5 pairs each (so really only 4 independent pieces
    # of information) - resampling by lin_id should show noticeably MORE
    # bootstrap spread in the "few lineages" case
    n_pairs = 20
    n = 2 * n_pairs
    pool_by_frame_and_age_dict = {(1, 0, None): list(range(n))}

    rng = np.random.default_rng(0)
    dist_many = make_distance_matrix(n, rng) + 2.0
    pairs_many = []
    for i in range(n_pairs):
        d = 1.0 + rng.normal(0, 0.3)
        dist_many[2 * i, 2 * i + 1] = dist_many[2 * i + 1, 2 * i] = d
        pairs_many.append((2 * i, 2 * i + 1, 1, 1, 0, 0, None, None, i))

    rng = np.random.default_rng(0)
    dist_few = make_distance_matrix(n, rng) + 2.0
    pairs_few = []
    rng_lineage = np.random.default_rng(1)
    n_lineages_few = 4
    pairs_per_lineage = n_pairs // n_lineages_few
    for lin_id in range(n_lineages_few):
        d = 1.0 + rng_lineage.normal(0, 0.3)
        for k in range(pairs_per_lineage):
            i = lin_id * pairs_per_lineage + k
            dist_few[2 * i, 2 * i + 1] = dist_few[2 * i + 1, 2 * i] = d
            pairs_few.append((2 * i, 2 * i + 1, 1, 1, 0, 0, None, None, lin_id))

    fc_many = bootstrap_fold_change(dist_many, pairs_many, pool_by_frame_and_age_dict, n_null_per_pair=50, n_bootstrap=1000, seed=5)
    fc_few  = bootstrap_fold_change(dist_few, pairs_few, pool_by_frame_and_age_dict, n_null_per_pair=50, n_bootstrap=1000, seed=5)

    assert fc_few.std() > fc_many.std() * 1.3, (
        f"expected notably MORE bootstrap variability when the same 20 pairs are clustered into just "
        f"4 lineages (std={fc_few.std():.4f}) than when spread across 20 independent lineages "
        f"(std={fc_many.std():.4f})"
    )
    print("PASS: bootstrap_fold_change is more variable when the same pairs cluster into fewer lineages")


def test_plot_fold_change_bars_runs_and_draws_reference_bars_at_one():
    rng = np.random.default_rng(0)
    fig = plot_fold_change_bars({
        'untreated': {
            'random cells': None,
            'same family': rng.normal(1.6, 0.1, 500),
            'sisters':     rng.normal(2.8, 0.2, 500),
        },
        'vemurafenib': {
            'random cells': None,
            'same family': rng.normal(1.6, 0.1, 500),
            'sisters':     rng.normal(2.5, 0.2, 500),
        },
    }, title='test')
    assert fig is not None

    ax = fig.axes[0]
    bar_heights = [p.get_height() for p in ax.patches]
    n_reference_bars = sum(abs(h - 1.0) < 1e-9 for h in bar_heights)
    assert n_reference_bars == 2, f"expected exactly 2 'random cells' reference bars drawn at 1.0 (one per group), found {n_reference_bars}"
    print("PASS: plot_fold_change_bars runs and draws its reference bar(s) at exactly 1.0")


def test_plot_fold_change_bars_rejects_too_many_groups():
    rng = np.random.default_rng(0)
    groups = {f'group{i}': {'random cells': None, 'sisters': rng.normal(2, 0.1, 100)} for i in range(6)}
    try:
        plot_fold_change_bars(groups)
    except AssertionError as e:
        assert 'colors' in str(e)
        print("PASS: plot_fold_change_bars rejects more groups than it has colors for")
        return
    raise AssertionError("expected plot_fold_change_bars to raise with too many groups")


def test_plot_pair_similarity_test_rejects_too_many_labels():
    rng = np.random.default_rng(0)
    observed = {f'group{i}': (rng.normal(0.3, 0.05, 10), rng.normal(0.5, 0.1, 100), 0.1) for i in range(6)}
    try:
        plot_pair_similarity_test(observed)
    except AssertionError as e:
        assert 'colors' in str(e)
        print("PASS: plot_pair_similarity_test rejects more labels than it has colors for")
        return
    raise AssertionError("expected plot_pair_similarity_test to raise with too many labels")


def test_plot_fold_change_by_degree_runs_with_multiple_series_and_missing_degrees():
    rng = np.random.default_rng(0)
    fig = plot_fold_change_by_degree({
        'area':         {1: rng.normal(2.5, 0.1, 300), 2: rng.normal(1.8, 0.1, 300), 3: rng.normal(1.1, 0.1, 300)},
        'eccentricity': {1: rng.normal(2.0, 0.1, 300), 2: None,                        3: rng.normal(1.0, 0.1, 300)},
        'solidity':     {1: rng.normal(1.5, 0.1, 300)},
    }, title='test')
    assert fig is not None
    print("PASS: plot_fold_change_by_degree runs without error with multiple series, some with missing/None degrees")


def test_plot_fold_change_by_degree_breaks_the_line_at_a_missing_degree():
    # regression test: a series missing a middle degree must NOT be
    # bridged by a straight line connecting its neighboring degrees -
    # the standard matplotlib way to show this is a NaN y-value at that
    # degree's own x position, which breaks the line's own Line2D data
    # rather than just omitting that x position from a sparser per-series
    # x array (which would instead draw a chord straight across the gap)
    rng = np.random.default_rng(0)
    fig = plot_fold_change_by_degree({
        'area': {1: rng.normal(2.0, 0.1, 200), 2: None, 3: rng.normal(1.0, 0.1, 200)},
    })
    ax = fig.axes[0]

    from matplotlib.container import ErrorbarContainer
    containers = [c for c in ax.containers if isinstance(c, ErrorbarContainer)]
    assert len(containers) == 1
    line = containers[0].lines[0]
    ydata = np.asarray(line.get_ydata(), dtype=float)

    # x positions are sorted degrees [1, 2, 3] - degree 2 (index 1) is the
    # missing one and must be NaN, not interpolated/bridged
    assert np.isnan(ydata[1]), "the missing degree (2) must be NaN in the plotted line's own y-data, not bridged"
    assert not np.isnan(ydata[0]) and not np.isnan(ydata[2]), "the present degrees (1 and 3) must still be plotted"
    print("PASS: plot_fold_change_by_degree breaks its line at a missing degree instead of bridging across it")


def test_plot_fold_change_by_degree_draws_a_legend():
    # the one deliberate exception to plot_fold_change_bars/plot_pair_similarity_test's
    # own no-legend convention - here every series shares the same x
    # positions (the degrees), so there's no tick label left to carry a
    # per-series name the way those two functions do instead
    rng = np.random.default_rng(0)
    fig = plot_fold_change_by_degree({
        'naive':   {1: rng.normal(2.0, 0.1, 200), 2: rng.normal(1.5, 0.1, 200)},
        'vem_1uM': {1: rng.normal(1.8, 0.1, 200), 2: rng.normal(1.2, 0.1, 200)},
    })
    ax = fig.axes[0]

    legend = ax.get_legend()
    assert legend is not None, "plot_fold_change_by_degree must draw a legend (unlike the bar/violin plots above)"
    legend_labels = {t.get_text() for t in legend.get_texts()}
    assert legend_labels == {'naive', 'vem_1uM'}
    print("PASS: plot_fold_change_by_degree draws a legend naming each series")


def test_plot_fold_change_by_degree_rejects_too_many_series():
    rng = np.random.default_rng(0)
    series = {f'feature{i}': {1: rng.normal(2, 0.1, 100)} for i in range(6)}
    try:
        plot_fold_change_by_degree(series)
    except AssertionError as e:
        assert 'colors' in str(e)
        print("PASS: plot_fold_change_by_degree rejects more series than it has colors for")
        return
    raise AssertionError("expected plot_fold_change_by_degree to raise with too many series")


if __name__ == '__main__':
    test_real_pairs_much_closer_than_pool_give_a_small_p_value()
    test_real_pairs_much_farther_than_pool_give_a_large_p_value()
    test_null_never_includes_a_self_pair_zero_distance()
    test_null_is_frame_matched_not_pooled_across_all_frames()
    test_null_is_age_matched_not_pooled_across_all_ages_within_a_frame()
    test_null_is_group_matched_not_pooled_across_all_groups_within_a_frame_and_age()
    test_draw_matched_null_raises_clearly_on_a_one_cell_self_bucket()
    test_bootstrap_cluster_effect_size_ci_excludes_zero_for_a_real_effect()
    test_bootstrap_cluster_effect_size_ci_includes_zero_for_no_effect()
    test_bootstrap_cluster_effect_size_is_more_variable_when_pairs_cluster_in_fewer_lineages()
    test_bootstrap_fold_change_near_one_for_no_effect()
    test_bootstrap_fold_change_above_one_for_a_real_effect()
    test_bootstrap_fold_change_is_more_variable_when_pairs_cluster_in_fewer_lineages()
    test_plot_pair_similarity_test_runs_with_multiple_markers()
    test_plot_pair_similarity_test_draws_one_violin_pair_per_group_with_no_legend()
    test_plot_pair_similarity_test_rejects_too_many_labels()
    test_plot_fold_change_bars_runs_and_draws_reference_bars_at_one()
    test_plot_fold_change_bars_rejects_too_many_groups()
    test_plot_fold_change_by_degree_runs_with_multiple_series_and_missing_degrees()
    test_plot_fold_change_by_degree_breaks_the_line_at_a_missing_degree()
    test_plot_fold_change_by_degree_draws_a_legend()
    test_plot_fold_change_by_degree_rejects_too_many_series()
    print("\nAll tests passed.")
