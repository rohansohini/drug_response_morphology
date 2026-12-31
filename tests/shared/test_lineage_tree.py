'''
Run directly: python3 tests/shared/test_lineage_tree.py
'''
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from shared.lineage_tree import (
    build_segments, find_sister_pairs, find_cousin_pairs, find_relative_pairs, find_parent_child_pairs,
    observations_in_range, real_index_pairs, pool_in_range,
    canonical_pair_observation, canonical_index_pairs, canonical_parent_child_index_pairs,
    build_age_by_cell, pool_by_frame_and_age, build_group_by_cell,
)
from shared.pair_similarity import pair_distance_permutation_test, bootstrap_fold_change


def make_df(rows):
    '''rows: list of (lin_id, frame, node_id, pred_node_id, pixel_id)'''
    return pd.DataFrame(rows, columns=['lin_id', 'frame', 'node_id', 'pred_node_id', 'pixel_id'])


def test_simple_chain_no_division_is_one_segment_with_no_pairs():
    # one lineage, 3 frames, never divides - node_id chains frame to frame
    df = make_df([
        (1, 1, 100, 0,   1),
        (1, 2, 101, 100, 1),
        (1, 3, 102, 101, 1),
    ])
    segments = build_segments(df)

    assert len(segments) == 1, f"expected exactly 1 segment (no division), got {len(segments)}"
    assert segments[0].observations == [(1, 1), (2, 1), (3, 1)]
    assert find_sister_pairs(segments) == []
    assert find_cousin_pairs(segments) == []
    print("PASS: a non-dividing chain is one segment with its full per-frame observation history, no pairs")


def test_one_division_produces_exactly_one_sister_pair():
    # mother (frames 1-2, node 100->101) divides at frame 3 into node 102 and 103
    df = make_df([
        (1, 1, 100, 0,   1),
        (1, 2, 101, 100, 1),
        (1, 3, 102, 101, 10),   # daughter A
        (1, 3, 103, 101, 11),   # daughter B
    ])
    segments = build_segments(df)

    assert len(segments) == 3, f"expected 3 segments (mother + 2 daughters), got {len(segments)}"
    sister_pairs = find_sister_pairs(segments)
    assert len(sister_pairs) == 1
    a, b = sister_pairs[0]
    assert {a.observations[0], b.observations[0]} == {(3, 10), (3, 11)}
    assert find_cousin_pairs(segments) == [], "neither daughter has divided again - no cousins yet"
    print("PASS: a single division produces exactly one sister pair and no cousin pairs")


def test_two_generations_produce_three_sister_pairs_and_four_cousin_pairs():
    # root divides at frame 2 into L and R; L divides at frame 4 into L1/L2;
    # R divides at frame 5 (a DIFFERENT frame than L's division) into R1/R2
    df = make_df([
        (1, 1, 1, 0, 1),                               # root, frame 1
        (1, 2, 2, 1, 1),                                # L, frame 2 (born at root's division)
        (1, 2, 3, 1, 2),                                # R, frame 2 (born at root's division)
        (1, 3, 4, 2, 1),                                # L continues, frame 3
        (1, 4, 5, 4, 10),                               # L1, frame 4 (L divides)
        (1, 4, 6, 4, 11),                               # L2, frame 4
        (1, 3, 7, 3, 2),                                # R continues, frame 3
        (1, 4, 8, 7, 2),                                # R continues, frame 4 (R divides LATER than L)
        (1, 5, 9, 8, 20),                                # R1, frame 5
        (1, 5, 10, 8, 21),                               # R2, frame 5
    ])
    segments = build_segments(df)

    # segments: root, L, R, L1, L2, R(continuation collapses into same R segment), R1, R2 = 7 total
    assert len(segments) == 7, f"expected 7 segments, got {len(segments)}"

    sister_pairs = find_sister_pairs(segments)
    assert len(sister_pairs) == 3, f"expected 3 sister pairs (L/R, L1/L2, R1/R2), got {len(sister_pairs)}"

    cousin_pairs = find_cousin_pairs(segments)
    assert len(cousin_pairs) == 4, f"expected 4 cousin pairs (L1,L2 x R1,R2), got {len(cousin_pairs)}"
    cousin_obs_pairs = {
        frozenset([a.observations[0], b.observations[0]]) for a, b in cousin_pairs
    }
    expected = {
        frozenset([(4, 10), (5, 20)]), frozenset([(4, 10), (5, 21)]),
        frozenset([(4, 11), (5, 20)]), frozenset([(4, 11), (5, 21)]),
    }
    assert cousin_obs_pairs == expected
    print("PASS: two generations produce 3 sister pairs and all 4 cross cousin pairs, even with parents dividing at different frames")


def test_cousins_require_both_parents_to_have_divided():
    # root divides into L/R; only L divides again - R never does, so there
    # are no cousins at all (cousins need BOTH parents' own children)
    df = make_df([
        (1, 1, 1, 0, 1),
        (1, 2, 2, 1, 1),   # L
        (1, 2, 3, 1, 2),   # R (never divides again)
        (1, 3, 4, 2, 10),  # L1
        (1, 3, 5, 2, 11),  # L2
    ])
    segments = build_segments(df)

    assert len(find_sister_pairs(segments)) == 2  # (L,R) and (L1,L2)
    assert find_cousin_pairs(segments) == [], "R never divided again - there should be no cousin pairs"
    print("PASS: no cousin pairs are produced unless BOTH parents went on to divide")


def test_pred_node_id_zero_mid_tree_starts_its_own_new_segment():
    # a tracking gap: the row at frame 3 has pred_node_id=0 - it gets its
    # own fresh segment, NOT folded into the root (regression test: this
    # used to be folded into the root, which was harmless here - this
    # gap row never divides again - but see the next test for the case
    # where it does)
    df = make_df([
        (1, 1, 1, 0, 1),
        (1, 2, 2, 1, 1),
        (1, 3, 3, 0, 1),   # gap: pred_node_id reset to 0, a new segment of its own
    ])
    segments = build_segments(df)

    assert len(segments) == 2, f"expected the root and the gap row as two separate segments, got {len(segments)}"
    obs_by_segment = sorted([s.observations for s in segments], key=lambda o: o[0])
    assert obs_by_segment == [[(1, 1), (2, 1)], [(3, 1)]]
    print("PASS: a mid-tree pred_node_id=0 row starts its own new, disconnected segment")


def test_gap_row_that_later_divides_does_not_corrupt_the_real_sister_pair():
    # regression test for a real bug: root divides into B and C at frame
    # 2 (the true sister pair). Separately, B has a tracking gap at frame
    # 3 (pred_node_id=0 again - a different physical situation, not a
    # real new root) and THEN divides at frame 4 into D and E.
    #
    # Before the fix, every pred_node_id==0 row was folded into the SAME
    # shared root segment - so B's gap row got merged into the root, and
    # when it later divided into D/E, those two children were attached
    # to the ROOT instead of to a segment of their own. That silently
    # destroyed the real (B, C) sister pair and fabricated a false one
    # between the root (which now improperly extended into B's later
    # frames) and E.
    df = make_df([
        (1, 1, 1, 0, 1),    # root
        (1, 2, 2, 1, 10),   # B (root's division)
        (1, 2, 3, 1, 11),   # C (root's division) - (B, C) is the one true sister pair
        (1, 3, 4, 0, 10),   # B's tracking gap - same physical cell as B, pred reset to 0
        (1, 4, 5, 4, 100),  # D (B's gap-segment divides)
        (1, 4, 6, 4, 101),  # E (B's gap-segment divides)
    ])
    segments = build_segments(df)

    sister_pairs = find_sister_pairs(segments)
    sister_obs_pairs = {frozenset([a.observations[0], b.observations[0]]) for a, b in sister_pairs}

    assert frozenset([(2, 10), (2, 11)]) in sister_obs_pairs, (
        "the true (B, C) sister pair must survive B's later tracking gap and division"
    )
    assert frozenset([(4, 100), (4, 101)]) in sister_obs_pairs, (
        "(D, E), born from B's gap-segment's own division, must be its own sister pair"
    )
    assert len(sister_pairs) == 2, (
        f"expected exactly 2 sister pairs ((B,C) and (D,E)), got {len(sister_pairs)} - "
        f"a third would mean a false pair was fabricated (e.g. root paired with D or E)"
    )
    print("PASS: a tracking gap that later divides doesn't fabricate a false sister pair or destroy the real one")


def test_a_segment_never_silently_gets_a_third_child():
    # belt-and-suspenders: child_counts' own assertion in _build_one_tree
    # already rules out a single node_id being the pred_node_id of more
    # than 2 rows (test_division_with_more_than_two_daughters_raises_clearly
    # covers that) - this covers the OTHER way a third child could have
    # been attached: two separate gap-segments (two different
    # pred_node_id==0 "entry points") both later dividing from what used
    # to be treated as the same shared root. With the fix, each gap row
    # is its own segment, so this can no longer happen - confirmed here
    # by checking no segment in a two-gap scenario ends up with more
    # than 2 children.
    df = make_df([
        (1, 1, 1, 0, 1),     # root
        (1, 2, 2, 0, 1),     # gap 1 - its own segment now
        (1, 2, 3, 0, 2),     # gap 2 - its own segment now
        (1, 3, 4, 2, 10), (1, 3, 5, 2, 11),   # gap 1's segment divides
        (1, 3, 6, 3, 20), (1, 3, 7, 3, 21),   # gap 2's segment divides
    ])
    segments = build_segments(df)
    for s in segments:
        children = [c for c in (s.left_child, s.right_child) if c is not None]
        assert len(children) <= 2
    print("PASS: no segment ever ends up with more than 2 children, even with multiple tracking gaps")


def test_independent_lin_ids_never_produce_cross_tree_pairs():
    df = make_df([
        (1, 1, 1, 0, 1), (1, 2, 2, 1, 1), (1, 2, 3, 1, 2),   # lin_id 1: one division
        (2, 1, 4, 0, 1), (2, 2, 5, 4, 1), (2, 2, 6, 4, 2),   # lin_id 2: one division
    ])
    segments = build_segments(df)

    assert len(segments) == 6
    sister_pairs = find_sister_pairs(segments)
    assert len(sister_pairs) == 2
    for a, b in sister_pairs:
        assert a.lin_id == b.lin_id, "a sister pair must never cross between two different lin_ids"
    print("PASS: segments from independent lin_ids never pair with each other")


def test_find_relative_pairs_degree_1_and_2_match_find_sister_and_cousin_pairs():
    df = make_df([
        (1, 1, 1, 0, 1), (1, 2, 2, 1, 1), (1, 2, 3, 1, 2),
        (1, 3, 4, 2, 10), (1, 3, 5, 2, 11), (1, 4, 6, 3, 20), (1, 4, 7, 3, 21),
    ])
    segments = build_segments(df)

    assert find_relative_pairs(segments, degree=1) == find_sister_pairs(segments)
    assert find_relative_pairs(segments, degree=2) == find_cousin_pairs(segments)
    print("PASS: find_relative_pairs(degree=1/2) match find_sister_pairs/find_cousin_pairs exactly")


def test_find_relative_pairs_degree_3_finds_second_cousins():
    # root -> L/R; L -> L1/L2, R -> R1/R2 (cousins at degree 2); only L1
    # and R1 go on to divide again, into L1a/L1b and R1a/R1b - these are
    # "second cousins" (degree 3, common great-grandparent = root)
    df = make_df([
        (1, 1, 1, 0, 1),
        (1, 2, 2, 1, 1), (1, 2, 3, 1, 2),          # L, R
        (1, 3, 4, 2, 10), (1, 3, 5, 2, 11),        # L1, L2
        (1, 3, 6, 3, 20), (1, 3, 7, 3, 21),        # R1, R2
        (1, 4, 8, 4, 100), (1, 4, 9, 4, 101),      # L1a, L1b (L2 never divides again)
        (1, 4, 10, 6, 200), (1, 4, 11, 6, 201),    # R1a, R1b (R2 never divides again)
    ])
    segments = build_segments(df)

    second_cousin_pairs = find_relative_pairs(segments, degree=3)
    assert len(second_cousin_pairs) == 4, (
        f"expected 4 second-cousin pairs (L1a/L1b x R1a/R1b), got {len(second_cousin_pairs)}"
    )
    obs_pairs = {frozenset([a.observations[0], b.observations[0]]) for a, b in second_cousin_pairs}
    expected = {
        frozenset([(4, 100), (4, 200)]), frozenset([(4, 100), (4, 201)]),
        frozenset([(4, 101), (4, 200)]), frozenset([(4, 101), (4, 201)]),
    }
    assert obs_pairs == expected
    print("PASS: find_relative_pairs(degree=3) finds second cousins, skipping branches that haven't divided that deep yet")


def test_find_relative_pairs_rejects_degree_below_1():
    try:
        find_relative_pairs([], degree=0)
    except AssertionError as e:
        assert 'degree' in str(e)
        print("PASS: find_relative_pairs rejects degree < 1")
        return
    raise AssertionError("expected find_relative_pairs to raise on degree=0")


def test_find_parent_child_pairs_one_division_produces_two_pairs():
    # mother (frames 1-2) divides at frame 3 into daughters A and B - this
    # must yield (mother, A) AND (mother, B), not just one pair the way
    # find_sister_pairs would (sisters pair the two daughters with EACH
    # OTHER; parent-child keeps the mother on her own side, against each
    # daughter separately)
    df = make_df([
        (1, 1, 100, 0,   1),
        (1, 2, 101, 100, 1),
        (1, 3, 102, 101, 10),   # daughter A
        (1, 3, 103, 101, 11),   # daughter B
    ])
    segments = build_segments(df)
    mother = next(s for s in segments if s.observations[0] == (1, 1))

    pairs = find_parent_child_pairs(segments)
    assert len(pairs) == 2, f"expected 2 parent-child pairs (mother-A, mother-B), got {len(pairs)}"
    assert {p[0] for p in pairs} == {mother}, "both pairs must have the SAME parent segment on side A"
    child_obs = {p[1].observations[0] for p in pairs}
    assert child_obs == {(3, 10), (3, 11)}
    print("PASS: a single division produces exactly 2 parent-child pairs, one per daughter, both against the same mother")


def test_find_parent_child_pairs_chain_of_multiple_divisions():
    # root divides at frame 2 into L/R; L divides again at frame 4 into
    # L1/L2 - 2 divisions total, so 4 parent-child pairs total (root-L,
    # root-R, L-L1, L-L2), each parent paired only with its OWN children
    df = make_df([
        (1, 1, 1, 0, 1),
        (1, 2, 2, 1, 1), (1, 2, 3, 1, 2),       # L, R (root's division)
        (1, 3, 4, 2, 1),                        # L continues
        (1, 4, 5, 4, 10), (1, 4, 6, 4, 11),     # L1, L2 (L's division)
    ])
    segments = build_segments(df)
    pairs = find_parent_child_pairs(segments)
    assert len(pairs) == 4, f"expected 4 parent-child pairs across 2 divisions, got {len(pairs)}"

    obs_pairs = {(p[0].observations[0], p[1].observations[0]) for p in pairs}
    expected = {
        ((1, 1), (2, 1)), ((1, 1), (2, 2)),     # root's division -> L, R
        ((2, 1), (4, 10)), ((2, 1), (4, 11)),   # L's division -> L1, L2
    }
    assert obs_pairs == expected, f"got {obs_pairs}"
    print("PASS: a chain of multiple divisions produces one parent-child pair per (division, daughter) combination, each parent paired only with its own children")


def test_find_parent_child_pairs_no_division_returns_nothing():
    df = make_df([
        (1, 1, 100, 0,   1),
        (1, 2, 101, 100, 1),
        (1, 3, 102, 101, 1),
    ])
    segments = build_segments(df)
    assert find_parent_child_pairs(segments) == [], "a lineage that never divides must produce no parent-child pairs at all"
    print("PASS: a lineage with no division produces no parent-child pairs")


def test_observations_in_range_filters_by_frame_and_cajal_survival():
    segment = build_segments(make_df([(1, 1, 1, 0, 1), (1, 2, 2, 1, 1), (1, 3, 3, 2, 1)]))[0]
    # frame 3's observation never made it into label_to_index (e.g. it
    # wasn't sampled for CAJAL) - must be silently skipped, not KeyError
    label_to_index = {(1, 1): 0, (2, 1): 1}

    assert observations_in_range(segment, (1, 2), label_to_index) == [0, 1]
    assert observations_in_range(segment, (2, 3), label_to_index) == [1]
    assert observations_in_range(segment, (1, 3), label_to_index) == [0, 1], (
        "frame 3's observation has no entry in label_to_index and must be dropped, not raise"
    )
    print("PASS: observations_in_range restricts to a frame range and drops observations that never got a CAJAL embedding")


def test_real_index_pairs_cross_combines_surviving_observations_on_both_sides():
    df = make_df([
        (1, 1, 1, 0, 1),
        (1, 2, 2, 1, 1), (1, 2, 3, 1, 2),            # A, B (the one division)
        (1, 3, 4, 2, 10), (1, 3, 5, 3, 20),          # A, B both keep tracking into frame 3
        (1, 4, 6, 4, 10), (1, 4, 7, 5, 20),          # ... and frame 4
    ])
    segments = build_segments(df)
    sister_pairs = find_sister_pairs(segments)
    assert len(sister_pairs) == 1, "expected exactly one division (A, B), each continuing as a chain afterward"

    # frame 2's observations are deliberately left out, so restricting to
    # frames 3-4 below exercises both the frame-range filter AND the
    # "this frame wasn't sampled" filter at once
    label_to_index = {(3, 10): 0, (4, 10): 1, (3, 20): 2, (4, 20): 3}

    index_pairs = real_index_pairs(sister_pairs, (3, 4), label_to_index)
    assert set(index_pairs) == {(0, 2), (0, 3), (1, 2), (1, 3)}, (
        "expected every combination of A's 2 surviving observations with B's 2, not just one pair"
    )
    print("PASS: real_index_pairs cross-combines every surviving observation on each side, not just one pair per relationship")


def test_pool_in_range_filters_by_frame_only():
    label_to_index = {(1, 1): 0, (2, 1): 1, (3, 1): 2}
    assert sorted(pool_in_range(label_to_index, (1, 2))) == [0, 1]
    assert sorted(pool_in_range(label_to_index, (1, 3))) == [0, 1, 2]
    print("PASS: pool_in_range keeps every embedded cell within a frame range, regardless of lineage")


def test_canonical_pair_observation_picks_the_earliest_surviving_frame():
    df = make_df([
        (1, 1, 1, 0, 1),
        (1, 2, 2, 1, 1), (1, 3, 3, 2, 1), (1, 4, 4, 3, 1),   # one continuing segment, frames 1-4
    ])
    segment = build_segments(df)[0]

    # frame 2 missing from label_to_index (never CAJAL-sampled) - the
    # earliest SURVIVING frame is 3, not 1 (outside frame_range) or 2.
    # The segment's true birth frame is 1, so age at frame 3 is 2.
    label_to_index = {(1, 1): 0, (3, 1): 1, (4, 1): 2}
    assert canonical_pair_observation(segment, (2, 4), label_to_index) == (3, 2, None, 1), (
        "group defaults to None when no group_by_cell is given"
    )

    # nothing survives in range at all
    assert canonical_pair_observation(segment, (10, 20), label_to_index) is None
    print("PASS: canonical_pair_observation picks the earliest surviving (in-range, CAJAL-embedded) frame, with its age since birth")


def test_canonical_pair_observation_includes_its_own_group_when_given():
    df = make_df([
        (1, 1, 1, 0, 1),
        (1, 2, 2, 1, 1), (1, 3, 3, 2, 1), (1, 4, 4, 3, 1),
    ])
    segment = build_segments(df)[0]
    label_to_index = {(1, 1): 0, (3, 1): 1, (4, 1): 2}
    group_by_cell = {(1, 1): 'dying', (3, 1): 'persister', (4, 1): 'persister'}

    assert canonical_pair_observation(segment, (2, 4), label_to_index, group_by_cell) == (3, 2, 'persister', 1)
    print("PASS: canonical_pair_observation includes the observation's own group when group_by_cell is given")


def test_canonical_pair_observation_age_is_zero_right_at_birth():
    # a fresh division: both daughters' first row IS their birth frame -
    # age must be 0 there, the common case canonical_index_pairs relies
    # on for age-matching a sister pair's null
    df = make_df([
        (1, 1, 1, 0, 1),
        (1, 2, 2, 1, 1), (1, 2, 3, 1, 2),   # daughters A, B born at frame 2
        (1, 3, 4, 2, 1), (1, 3, 5, 3, 2),   # both continue into frame 3 (age 1 there)
    ])
    segments = build_segments(df)
    a, b = find_sister_pairs(segments)[0]
    label_to_index = {(2, 1): 0, (2, 2): 1, (3, 1): 2, (3, 2): 3}

    assert canonical_pair_observation(a, (2, 3), label_to_index)[:2] == (2, 0)
    assert canonical_pair_observation(b, (2, 3), label_to_index)[:2] == (2, 0)
    # if frame 2 weren't available, the earliest surviving frame (3) is age 1, not 0
    assert canonical_pair_observation(a, (3, 3), label_to_index)[:2] == (3, 1)
    print("PASS: a cell's age is 0 right at its own birth frame, and counts up from there")


def test_canonical_pair_observation_picks_the_latest_surviving_frame_when_requested():
    df = make_df([
        (1, 1, 1, 0, 1),
        (1, 2, 2, 1, 1), (1, 3, 3, 2, 1), (1, 4, 4, 3, 1),   # one continuing segment, frames 1-4
    ])
    segment = build_segments(df)[0]

    # frame 4 missing from label_to_index - the latest SURVIVING frame is
    # 3, not 4 (never embedded) or 2 (not latest). Birth frame is 1, so
    # age at frame 3 is 2 - same age canonical_pair_observation's own
    # earliest-frame test gets for this same segment/range, since it's
    # the same (frame, age) pair, just reached from the other end.
    label_to_index = {(1, 1): 0, (2, 1): 1, (3, 1): 2}
    assert canonical_pair_observation(segment, (1, 4), label_to_index, use_latest=True) == (3, 2, None, 2)

    # nothing survives in range at all
    assert canonical_pair_observation(segment, (10, 20), label_to_index, use_latest=True) is None
    print("PASS: canonical_pair_observation picks the latest surviving frame when use_latest=True")


def test_canonical_parent_child_index_pairs_uses_parents_latest_and_childs_earliest():
    # mother tracked at frames 1-2, divides at frame 3 into daughters A, B
    # (each then tracked on into frame 4). The parent-child pair must use
    # the MOTHER's own LATEST frame (2, her last frame before dividing),
    # not her earliest (1) - and the CHILD's own EARLIEST frame (3, right
    # after birth), not its latest (4) - a deliberately cross-frame pair,
    # unlike every same-generation relative pair's shared-frame convention.
    df = make_df([
        (1, 1, 100, 0,   1),
        (1, 2, 101, 100, 1),
        (1, 3, 102, 101, 10), (1, 4, 104, 102, 10),   # daughter A, frames 3-4
        (1, 3, 103, 101, 11), (1, 4, 105, 103, 11),   # daughter B, frames 3-4
    ])
    segments = build_segments(df)
    pairs = find_parent_child_pairs(segments)
    assert len(pairs) == 2

    label_to_index = {(1, 1): 0, (2, 1): 1, (3, 10): 2, (4, 10): 3, (3, 11): 4, (4, 11): 5}
    canonical_pairs = canonical_parent_child_index_pairs(pairs, (1, 4), label_to_index)
    assert len(canonical_pairs) == 2

    for idx_parent, idx_child, frame_parent, frame_child, age_parent, age_child, *_ in canonical_pairs:
        assert frame_parent == 2, f"parent side must use her latest frame (2), got {frame_parent}"
        assert idx_parent == 1
        assert age_parent == 1, "mother's age at her own last frame (2), born at frame 1"
        assert frame_child == 3, f"child side must use its earliest frame (3), got {frame_child}"
        assert age_child == 0, "a daughter's age right at her own birth frame is 0"
    print("PASS: canonical_parent_child_index_pairs uses the parent's own latest surviving frame and the child's own earliest")


def test_canonical_parent_child_index_pairs_drops_a_pair_missing_either_side():
    df = make_df([
        (1, 1, 100, 0,   1),
        (1, 2, 101, 100, 1),
        (1, 3, 102, 101, 10), (1, 3, 103, 101, 11),
    ])
    segments = build_segments(df)
    pairs = find_parent_child_pairs(segments)

    label_to_index = {(2, 1): 0}   # only the mother's observation survived, no daughter
    assert canonical_parent_child_index_pairs(pairs, (1, 3), label_to_index) == []
    print("PASS: canonical_parent_child_index_pairs drops a pair with no surviving observation on one side")


def test_parent_child_pairs_with_no_real_effect_show_no_spurious_signal():
    # bias check for the cross-frame null-matching design: a parent-child
    # pair's own two sides ALWAYS land in different (frame, age) buckets
    # (the mother's last frame vs. the daughter's first), unlike a sister
    # pair's usually-shared one - this confirms that mismatch alone, with
    # ZERO real inherited similarity anywhere, does not produce a
    # spurious "pairs are more alike than random" result. 30 independent
    # lineages, each one division (root at frame 1 -> 2 daughters at
    # frame 2) - 60 real parent-child pairs total, fed through the exact
    # same find_parent_child_pairs/canonical_parent_child_index_pairs path
    # production code uses, against a distance matrix with NO special
    # closeness planted anywhere (every distance is independently drawn
    # from the same distribution, root-daughter included).
    rows = []
    node_id = 1   # starts at 1, not 0 - node_id 0 is pred_node_id's own "no predecessor" sentinel
    for lin_id in range(30):
        rows.append((lin_id, 1, node_id, 0, lin_id * 10))
        root_node = node_id
        node_id += 1
        rows.append((lin_id, 2, node_id, root_node, lin_id * 10 + 1))
        node_id += 1
        rows.append((lin_id, 2, node_id, root_node, lin_id * 10 + 2))
        node_id += 1
    df = make_df(rows)
    segments = build_segments(df)
    pairs = find_parent_child_pairs(segments)
    assert len(pairs) == 60, f"expected 2 parent-child pairs x 30 independent lineages, got {len(pairs)}"

    # index 0-29: the 30 roots (frame 1, age 0); index 30-89: the 60
    # daughters (frame 2, age 0) - built straight from each lineage's own
    # root/daughter pixel_ids above, in the same order rows was built
    label_to_index = {}
    for lin_id in range(30):
        label_to_index[(1, lin_id * 10)] = lin_id
        label_to_index[(2, lin_id * 10 + 1)] = 30 + 2 * lin_id
        label_to_index[(2, lin_id * 10 + 2)] = 30 + 2 * lin_id + 1

    n = 90
    pool_by_frame_and_age_dict = {(1, 0, None): list(range(30)), (2, 0, None): list(range(30, 90))}
    canonical_pairs = canonical_parent_child_index_pairs(pairs, (1, 2), label_to_index)
    assert len(canonical_pairs) == 60

    # a single random draw's own p-value/effect size is itself noisy under
    # a true null (p is uniform[0,1] by construction, however large the
    # sample) - a systematic bias from the frame/age mismatch alone would
    # instead show up as the AVERAGE effect size across many independent
    # distance-matrix draws drifting away from 0, which pure sampling
    # noise would not do
    effect_sizes = []
    for seed in range(30):
        rng = np.random.default_rng(seed)
        dist = rng.random((n, n)) + 1.0   # every distance (root-root, root-daughter, daughter-daughter alike) from the SAME distribution
        dist = (dist + dist.T) / 2
        np.fill_diagonal(dist, 0)
        _, _, _, effect_size = pair_distance_permutation_test(
            dist, canonical_pairs, pool_by_frame_and_age_dict, n_null_per_pair=200, seed=11,
        )
        effect_sizes.append(effect_size)
    mean_effect_size = np.mean(effect_sizes)
    assert abs(mean_effect_size) < 0.08, (
        f"expected the mean effect size across 30 independent no-real-effect draws to be near 0 (no "
        f"systematic bias from the parent/child frame/age mismatch alone), got {mean_effect_size:.3f}"
    )

    rng = np.random.default_rng(0)
    dist = rng.random((n, n)) + 1.0
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0)
    fold = bootstrap_fold_change(dist, canonical_pairs, pool_by_frame_and_age_dict, n_null_per_pair=100, n_bootstrap=500, seed=12)
    ci_low, ci_high = np.percentile(fold, [2.5, 97.5])
    assert ci_low < 1.0 < ci_high, f"expected the fold-change CI to span 1 (no effect), got [{ci_low}, {ci_high}]"
    print("PASS: parent-child pairs with no real effect show no systematic spurious signal from their inherent frame/age mismatch alone")


def test_canonical_index_pairs_collapses_each_relationship_to_one_observation():
    # same setup as test_real_index_pairs_cross_combines_surviving_observations_on_both_sides:
    # A and B each survive in frames 3 AND 4 - real_index_pairs would give
    # 4 "pairs" from this ONE relationship; canonical_index_pairs must
    # give exactly 1, using each side's EARLIEST surviving frame (3).
    # A and B were both born at frame 2, so their age at frame 3 is 1.
    df = make_df([
        (1, 1, 1, 0, 1),
        (1, 2, 2, 1, 1), (1, 2, 3, 1, 2),            # A, B (the one division)
        (1, 3, 4, 2, 10), (1, 3, 5, 3, 20),          # A, B both keep tracking into frame 3
        (1, 4, 6, 4, 10), (1, 4, 7, 5, 20),          # ... and frame 4
    ])
    segments = build_segments(df)
    sister_pairs = find_sister_pairs(segments)
    assert len(sister_pairs) == 1

    label_to_index = {(3, 10): 0, (4, 10): 1, (3, 20): 2, (4, 20): 3}

    pairs = canonical_index_pairs(sister_pairs, (3, 4), label_to_index)
    assert pairs == [(0, 2, 3, 3, 1, 1, None, None, 1)], (
        f"expected exactly ONE entry (A's frame-3 index, B's frame-3 index, frame 3, frame 3, "
        f"age 1, age 1, group None, group None, lin_id 1), not every frame combination, got {pairs}"
    )
    print("PASS: canonical_index_pairs collapses one true relationship with many surviving frame combinations down to exactly one observation")


def test_canonical_index_pairs_includes_each_sides_own_group_when_given():
    df = make_df([
        (1, 1, 1, 0, 1),
        (1, 2, 2, 1, 1), (1, 2, 3, 1, 2),   # A, B born at frame 2 (the one division)
    ])
    segments = build_segments(df)
    sister_pairs = find_sister_pairs(segments)
    label_to_index = {(2, 1): 0, (2, 2): 1}
    group_by_cell = {(2, 1): 'proliferator', (2, 2): 'dying'}

    pairs = canonical_index_pairs(sister_pairs, (2, 2), label_to_index, group_by_cell)
    assert pairs == [(0, 1, 2, 2, 0, 0, 'proliferator', 'dying', 1)], (
        "a real pair's own two sides keep their own (possibly different) groups, not forced to match"
    )
    print("PASS: canonical_index_pairs carries each side's own group through, even when the two sides differ")


def test_canonical_index_pairs_drops_a_pair_missing_either_side():
    df = make_df([
        (1, 1, 1, 0, 1),
        (1, 2, 2, 1, 1), (1, 2, 3, 1, 2),
    ])
    segments = build_segments(df)
    sister_pairs = find_sister_pairs(segments)

    label_to_index = {(2, 1): 0}   # only A's observation survived, not B's
    assert canonical_index_pairs(sister_pairs, (1, 2), label_to_index) == []
    print("PASS: canonical_index_pairs drops a pair with no surviving observation on one side")


def test_build_age_by_cell_counts_frames_since_each_segments_own_birth():
    df = make_df([
        (1, 1, 1, 0, 1),
        (1, 2, 2, 1, 1), (1, 2, 3, 1, 2),            # A, B born at frame 2 (age 0 there)
        (1, 3, 4, 2, 10), (1, 4, 5, 4, 10),          # A continues: age 1 at frame 3, age 2 at frame 4
    ])
    segments = build_segments(df)
    age_by_cell = build_age_by_cell(segments)

    assert age_by_cell[(1, 1)] == 0, "the root's own first frame is age 0"
    assert age_by_cell[(2, 1)] == 0 and age_by_cell[(2, 2)] == 0, "A and B are both age 0 right at their birth frame"
    assert age_by_cell[(3, 10)] == 1
    assert age_by_cell[(4, 10)] == 2
    print("PASS: build_age_by_cell counts each observation's age from its own segment's birth frame")


def test_pool_by_frame_and_age_groups_by_both_and_respects_range():
    # two cells at frame 1 but DIFFERENT ages (one just born, one
    # continuing from an earlier frame outside this df) must land in
    # different buckets even though they share a frame
    df = make_df([
        (1, 1, 1, 0, 100),    # age 0 at frame 1 (its own birth)
        (2, -1, 2, 0, 200), (2, 1, 3, 2, 200),   # born at frame -1, so age 2 at frame 1
        (3, 1, 4, 0, 300),    # a second lin_id, also age 0 at frame 1
        (4, 2, 5, 0, 400),    # frame 2, age 0
        (5, 3, 6, 0, 500),    # frame 3 - outside the requested range below
    ])
    segments = build_segments(df)
    age_by_cell = build_age_by_cell(segments)
    label_to_index = {(1, 100): 0, (1, 200): 1, (1, 300): 2, (2, 400): 3, (3, 500): 4}

    pools = pool_by_frame_and_age(label_to_index, (1, 2), age_by_cell)
    assert sorted(pools[(1, 0, None)]) == [0, 2], "the two age-0 cells at frame 1 share a bucket (group defaults to None)"
    assert pools[(1, 2, None)] == [1], "the age-2 cell at frame 1 is in its OWN bucket, not mixed with the age-0 cells"
    assert pools[(2, 0, None)] == [3]
    assert (3, 0, None) not in pools, "frame 3 is outside the requested range, should not appear at all"
    print("PASS: pool_by_frame_and_age groups embedded cells by (frame, age), restricted to the given range")


def test_pool_by_frame_and_age_also_stratifies_by_group_when_given():
    # two cells sharing the same (frame, age) but DIFFERENT groups must
    # land in different buckets
    df = make_df([
        (1, 1, 1, 0, 100),   # age 0 at frame 1
        (2, 1, 2, 0, 200),   # also age 0 at frame 1, but a different lin_id/group
    ])
    segments = build_segments(df)
    age_by_cell = build_age_by_cell(segments)
    label_to_index = {(1, 100): 0, (1, 200): 1}
    group_by_cell = {(1, 100): 'proliferator', (1, 200): 'dying'}

    pools = pool_by_frame_and_age(label_to_index, (1, 1), age_by_cell, group_by_cell)
    assert pools[(1, 0, 'proliferator')] == [0]
    assert pools[(1, 0, 'dying')] == [1]
    assert (1, 0, None) not in pools, "no cell should land in the group=None bucket once group_by_cell is given"
    print("PASS: pool_by_frame_and_age additionally splits (frame, age) buckets by group when group_by_cell is given")


def test_build_group_by_cell_normalizes_nan_to_none():
    df = pd.DataFrame({
        'frame': [1, 1, 2],
        'pixel_id': [10, 20, 10],
        'm_label': [1.0, float('nan'), 3.0],
    })
    group_by_cell = build_group_by_cell(df, 'm_label')
    assert group_by_cell == {(1, 10): 1.0, (1, 20): None, (2, 10): 3.0}
    print("PASS: build_group_by_cell normalizes NaN to a single consistent None sentinel")


def test_pool_by_frame_and_age_raises_on_a_cell_missing_from_age_by_cell():
    label_to_index = {(1, 1): 0}
    try:
        pool_by_frame_and_age(label_to_index, (1, 1), age_by_cell={})
    except AssertionError as e:
        assert 'no entry in age_by_cell' in str(e)
        print("PASS: pool_by_frame_and_age raises clearly when a CAJAL-embedded cell has no age (mismatched tree/tracking data)")
        return
    raise AssertionError("expected pool_by_frame_and_age to raise on a cell missing from age_by_cell")


def test_division_with_more_than_two_daughters_raises_clearly():
    df = make_df([
        (1, 1, 1, 0, 1),
        (1, 2, 2, 1, 1), (1, 2, 3, 1, 2), (1, 2, 4, 1, 3),   # 3 rows reference node 1 - not supported
    ])
    try:
        build_segments(df)
    except AssertionError as e:
        assert 'more than 2' in str(e)
        print("PASS: a division producing more than 2 daughters raises clearly")
        return
    raise AssertionError("expected build_segments to raise on a >2-daughter division")


def test_predecessor_appearing_after_successor_raises_clearly():
    # node 2's row references pred_node_id 1, but node 1's own row is
    # MISSING entirely from df - this must raise, not silently drop the cell
    df = make_df([
        (1, 2, 2, 1, 1),
    ])
    try:
        build_segments(df)
    except AssertionError as e:
        assert 'no earlier-frame row provided' in str(e)
        print("PASS: a row whose predecessor was never seen raises clearly")
        return
    raise AssertionError("expected build_segments to raise on an unresolvable pred_node_id")


if __name__ == '__main__':
    test_simple_chain_no_division_is_one_segment_with_no_pairs()
    test_one_division_produces_exactly_one_sister_pair()
    test_two_generations_produce_three_sister_pairs_and_four_cousin_pairs()
    test_cousins_require_both_parents_to_have_divided()
    test_pred_node_id_zero_mid_tree_starts_its_own_new_segment()
    test_gap_row_that_later_divides_does_not_corrupt_the_real_sister_pair()
    test_a_segment_never_silently_gets_a_third_child()
    test_independent_lin_ids_never_produce_cross_tree_pairs()
    test_find_relative_pairs_degree_1_and_2_match_find_sister_and_cousin_pairs()
    test_find_relative_pairs_degree_3_finds_second_cousins()
    test_find_relative_pairs_rejects_degree_below_1()
    test_find_parent_child_pairs_one_division_produces_two_pairs()
    test_find_parent_child_pairs_chain_of_multiple_divisions()
    test_find_parent_child_pairs_no_division_returns_nothing()
    test_observations_in_range_filters_by_frame_and_cajal_survival()
    test_real_index_pairs_cross_combines_surviving_observations_on_both_sides()
    test_pool_in_range_filters_by_frame_only()
    test_canonical_pair_observation_picks_the_earliest_surviving_frame()
    test_canonical_pair_observation_age_is_zero_right_at_birth()
    test_canonical_pair_observation_includes_its_own_group_when_given()
    test_canonical_pair_observation_picks_the_latest_surviving_frame_when_requested()
    test_canonical_parent_child_index_pairs_uses_parents_latest_and_childs_earliest()
    test_canonical_parent_child_index_pairs_drops_a_pair_missing_either_side()
    test_parent_child_pairs_with_no_real_effect_show_no_spurious_signal()
    test_canonical_index_pairs_collapses_each_relationship_to_one_observation()
    test_canonical_index_pairs_includes_each_sides_own_group_when_given()
    test_canonical_index_pairs_drops_a_pair_missing_either_side()
    test_build_age_by_cell_counts_frames_since_each_segments_own_birth()
    test_pool_by_frame_and_age_groups_by_both_and_respects_range()
    test_pool_by_frame_and_age_also_stratifies_by_group_when_given()
    test_build_group_by_cell_normalizes_nan_to_none()
    test_pool_by_frame_and_age_raises_on_a_cell_missing_from_age_by_cell()
    test_division_with_more_than_two_daughters_raises_clearly()
    test_predecessor_appearing_after_successor_raises_clearly()
    print("\nAll tests passed.")
