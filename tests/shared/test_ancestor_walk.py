'''
Run directly: python3 tests/shared/test_ancestor_walk.py
'''
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from shared.ancestor_walk import walk_ancestors_to_frames


def make_df(rows):
    '''rows: list of (node_id, pred_node_id, frame, pixel_id)'''
    return pd.DataFrame(rows, columns=['node_id', 'pred_node_id', 'frame', 'pixel_id'])


def test_simple_chain_resolves_every_target_frame():
    # one lineage, no division, frames 1-7 - day0_frame=7, target frames 1-5
    df = make_df([
        (1, 0, 1, 11),
        (2, 1, 2, 12),
        (3, 2, 3, 13),
        (4, 3, 4, 14),
        (5, 4, 5, 15),
        (6, 5, 6, 16),
        (7, 6, 7, 17),
    ])
    result = walk_ancestors_to_frames(df, day0_frame=7, target_frames=[1, 2, 3, 4, 5])

    assert len(result) == 5, f"expected one row per target frame, got {len(result)}"
    by_frame = result.set_index('frame')
    for frame, (node_id, pixel_id) in {1: (1, 11), 2: (2, 12), 3: (3, 13), 4: (4, 14), 5: (5, 15)}.items():
        assert by_frame.loc[frame, 'ancestor_node_id'] == node_id
        assert by_frame.loc[frame, 'pixel_id'] == pixel_id
        assert by_frame.loc[frame, 'n_ancestor_divisions'] == 0, "no division ever happened in this lineage"
    print("PASS: a simple, non-dividing chain resolves every target frame with 0 divisions")


def test_tracking_gap_excludes_only_the_frames_before_it():
    # tracking resumes at frame 3 with pred_node_id=0 (a gap) - frames 1
    # and 2 are unreachable for this day-0 cell, but 3/4/5 still resolve
    df = make_df([
        (3, 0, 3, 13),   # gap starts here - no earlier row at all
        (4, 3, 4, 14),
        (5, 4, 5, 15),
        (6, 5, 6, 16),
        (7, 6, 7, 17),
    ])
    result = walk_ancestors_to_frames(df, day0_frame=7, target_frames=[1, 2, 3, 4, 5])

    assert set(result['frame']) == {3, 4, 5}, (
        f"expected only frames 3/4/5 to resolve (1/2 are before the tracking gap), got {sorted(result['frame'])}"
    )
    print("PASS: a tracking gap excludes only the target frames before it, not the whole lineage")


def test_missing_frame_6_is_simply_never_produced_and_doesnt_break_the_walk():
    # frame 6 has NO rows at all for ANY lineage (matches
    # vem_1uM_144hrsbefore's own real frame-6 gap) - the day0_frame=7
    # row's own pred_node_id points directly to frame 5's node, skipping
    # the missing frame number entirely, same as append_labels.py's
    # forward walk already tolerates
    df = make_df([
        (1, 0, 1, 11),
        (2, 1, 2, 12),
        (3, 2, 3, 13),
        (4, 3, 4, 14),
        (5, 4, 5, 15),
        # no frame 6 row anywhere
        (7, 5, 7, 17),   # day0 row's pred_node_id (5) jumps straight to frame 5's node
    ])
    result = walk_ancestors_to_frames(df, day0_frame=7, target_frames=[1, 2, 3, 4, 5])

    assert set(result['frame']) == {1, 2, 3, 4, 5}
    assert not df['frame'].eq(6).any(), "sanity check: this df really has no frame-6 row at all"
    print("PASS: a target-frame list that never includes a globally-missing frame (6) walks through it with no special-casing needed")


def test_division_is_counted_once_per_crossing_not_per_frame():
    # root (frame 1) -> continues to frame 2 -> divides at frame 3 into
    # node 10 (our day0 cell's own ancestor) and node 11 (its sister,
    # irrelevant here) -> node 10 continues straight through frame 7
    df = make_df([
        (1, 0, 1, 1),
        (2, 1, 2, 1),
        (10, 2, 3, 10),   # daughter A (our ancestor) - born at frame 3's division
        (11, 2, 3, 11),   # daughter B (sister - same division, never walked)
        (20, 10, 4, 10),
        (21, 20, 5, 10),
        (22, 21, 6, 10),
        (23, 22, 7, 10),  # day0 cell
    ])
    result = walk_ancestors_to_frames(df, day0_frame=7, target_frames=[1, 2, 3, 4, 5])
    by_frame = result.set_index('frame')

    assert by_frame.loc[1, 'n_ancestor_divisions'] == 0, "frame 1 is before the only division"
    assert by_frame.loc[2, 'n_ancestor_divisions'] == 0, "frame 2 is still before the division"
    assert by_frame.loc[3, 'n_ancestor_divisions'] == 1, "frame 3 is the division's own daughter row"
    assert by_frame.loc[4, 'n_ancestor_divisions'] == 1, "frame 4 is a plain continuation after the division - still 1"
    assert by_frame.loc[5, 'n_ancestor_divisions'] == 1
    print("PASS: a division is counted exactly once, at the frame it actually happened, not once per subsequent frame")


def test_long_non_dividing_lineage_resolves_every_frame_with_zero_divisions():
    # a long single track, 20 frames, never divides - day0_frame=20,
    # target frames 1-5 (same shape as the real analysis's frame window,
    # just over a longer non-dividing lineage than the other tests use)
    rows = [(1, 0, 1, 100)]
    for frame in range(2, 21):
        rows.append((frame, frame - 1, frame, 100 + frame - 1))
    df = make_df(rows)

    result = walk_ancestors_to_frames(df, day0_frame=20, target_frames=[1, 2, 3, 4, 5])
    assert set(result['frame']) == {1, 2, 3, 4, 5}
    assert (result['n_ancestor_divisions'] == 0).all()
    print("PASS: a long single-track (no division) lineage resolves every target frame with 0 divisions throughout")


def test_day0_node_ids_restricts_which_day0_cells_are_walked():
    df = make_df([
        (1, 0, 1, 11), (2, 1, 2, 12), (3, 2, 3, 13),   # lineage A -> day0 node 3
        (4, 0, 1, 14), (5, 4, 2, 15), (6, 5, 3, 16),   # lineage B -> day0 node 6
    ])
    result = walk_ancestors_to_frames(df, day0_frame=3, target_frames=[1, 2], day0_node_ids=[3])
    assert set(result['day0_node_id']) == {3}, "lineage B's day0 cell (node 6) must be excluded when not requested"
    print("PASS: day0_node_ids restricts the walk to only the requested day-0 cells")


def test_day0_cell_with_pred_node_id_zero_itself_resolves_nothing():
    # a tracking gap right at the day0 row itself - no earlier history at
    # all for this cell, every target frame stays unresolved
    df = make_df([(1, 0, 7, 11)])
    result = walk_ancestors_to_frames(df, day0_frame=7, target_frames=[1, 2, 3, 4, 5])
    assert result.empty
    print("PASS: a day-0 cell with no earlier history at all (pred_node_id=0 on its own row) resolves zero target frames")


def test_duplicate_node_id_raises():
    df = make_df([(1, 0, 1, 11), (1, 0, 1, 12)])
    try:
        walk_ancestors_to_frames(df, day0_frame=2, target_frames=[1])
    except AssertionError as e:
        assert 'duplicate node_id' in str(e)
        print("PASS: a duplicate node_id raises clearly instead of silently picking one row")
        return
    raise AssertionError("expected a duplicate node_id to raise")


def test_target_frame_not_before_day0_frame_raises():
    df = make_df([(1, 0, 1, 11)])
    try:
        walk_ancestors_to_frames(df, day0_frame=3, target_frames=[1, 3])
    except AssertionError as e:
        assert 'target frame' in str(e)
        print("PASS: a target frame >= day0_frame raises clearly")
        return
    raise AssertionError("expected a target frame >= day0_frame to raise")


if __name__ == '__main__':
    test_simple_chain_resolves_every_target_frame()
    test_tracking_gap_excludes_only_the_frames_before_it()
    test_missing_frame_6_is_simply_never_produced_and_doesnt_break_the_walk()
    test_division_is_counted_once_per_crossing_not_per_frame()
    test_long_non_dividing_lineage_resolves_every_frame_with_zero_divisions()
    test_day0_node_ids_restricts_which_day0_cells_are_walked()
    test_day0_cell_with_pred_node_id_zero_itself_resolves_nothing()
    test_duplicate_node_id_raises()
    test_target_frame_not_before_day0_frame_raises()
    print("\nAll tests passed.")
