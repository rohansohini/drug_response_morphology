'''
Run directly: python3 tests/shared/test_descendant_walk.py
'''
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from shared.descendant_walk import walk_descendants_to_frames


def make_df(rows):
    '''rows: list of (node_id, pred_node_id, frame, pixel_id)'''
    return pd.DataFrame(rows, columns=['node_id', 'pred_node_id', 'frame', 'pixel_id'])


def test_simple_chain_resolves_every_target_frame():
    # one lineage, no division, frames 7 (day0) through 11 - day0_frame=7,
    # target frames 7-11 (day0_frame itself included - it's the day-0
    # cell's own row, trivially resolved)
    df = make_df([
        (7, 0, 7, 71),
        (8, 7, 8, 81),
        (9, 8, 9, 91),
        (10, 9, 10, 101),
        (11, 10, 11, 111),
    ])
    result = walk_descendants_to_frames(df, day0_frame=7, target_frames=[7, 8, 9, 10, 11])

    assert len(result) == 5, f"expected one row per target frame, got {len(result)}"
    by_frame = result.set_index('frame')
    for frame, (node_id, pixel_id) in {7: (7, 71), 8: (8, 81), 9: (9, 91), 10: (10, 101), 11: (11, 111)}.items():
        assert by_frame.loc[frame, 'descendant_node_id'] == node_id
        assert by_frame.loc[frame, 'pixel_id'] == pixel_id
        assert by_frame.loc[frame, 'n_descendant_divisions'] == 0, "no division ever happened in this lineage"
    print("PASS: a simple, non-dividing chain resolves every target frame forward, including day0_frame itself")


def test_division_ends_the_track_but_keeps_the_row_it_happened_at():
    # day0 cell (node 7) continues to frame 9, then DIVIDES into node 20
    # and node 21 (its sister) at frame 10 - frames 7/8/9 (the day0 cell's
    # own single physical track) must resolve; frames 10/11 must not,
    # since neither daughter is ever followed
    df = make_df([
        (7, 0, 7, 71),
        (8, 7, 8, 81),
        (9, 8, 9, 91),
        (20, 9, 10, 20),   # daughter A - never followed
        (21, 9, 10, 21),   # daughter B - never followed
    ])
    result = walk_descendants_to_frames(df, day0_frame=7, target_frames=[7, 8, 9, 10, 11])

    assert set(result['frame']) == {7, 8, 9}, (
        f"expected only frames 7/8/9 to resolve (division happens going into frame 10), got {sorted(result['frame'])}"
    )
    by_frame = result.set_index('frame')
    assert by_frame.loc[9, 'descendant_node_id'] == 9, "frame 9 - the row the division happened AT - must still be included"
    assert (result['n_descendant_divisions'] == 0).all(), (
        "n_descendant_divisions must always be 0 by this walk's own stop-at-first-division design "
        "(a resolved row only exists because its track hasn't divided yet)"
    )
    print("PASS: a division ends the track going forward, but the row it divided at is still resolved")


def test_tracking_gap_ends_the_track_from_there_on():
    # day0 cell tracked through frame 9, then lost (no row anywhere
    # references node 9 as its own pred_node_id) - frames 10/11 never resolve
    df = make_df([
        (7, 0, 7, 71),
        (8, 7, 8, 81),
        (9, 8, 9, 91),
        # tracking lost after frame 9 - no frame 10/11 row for this lineage at all
    ])
    result = walk_descendants_to_frames(df, day0_frame=7, target_frames=[7, 8, 9, 10, 11])

    assert set(result['frame']) == {7, 8, 9}, (
        f"expected only frames 7/8/9 to resolve (tracking gap after frame 9), got {sorted(result['frame'])}"
    )
    print("PASS: a tracking gap ends the track from there on, excluding (not fabricating) the frames after it")


def test_long_non_dividing_lineage_resolves_every_frame():
    # a long single track, day0_frame=7 through frame 26, never divides -
    # target frames 7-11 (same shape as the real analysis's post-day0
    # frame window, just over a longer non-dividing lineage than the
    # other tests use)
    rows = [(7, 0, 7, 700)]
    for frame in range(8, 27):
        rows.append((frame, frame - 1, frame, 700 + frame - 7))
    df = make_df(rows)

    result = walk_descendants_to_frames(df, day0_frame=7, target_frames=[7, 8, 9, 10, 11])
    assert set(result['frame']) == {7, 8, 9, 10, 11}
    print("PASS: a long single-track (no division, no gap) lineage resolves every target frame forward")


def test_missing_frame_is_simply_never_produced_and_doesnt_break_the_walk():
    # frame 9 has NO rows at all for ANY lineage (mirrors
    # vem_1uM_144hrsbefore's own real frame-6 gap, just placed after
    # day0_frame here) - node 8 (frame 8)'s only child jumps straight to
    # frame 10's node, skipping the missing frame number entirely, same
    # as append_labels.py's own forward walk already tolerates
    df = make_df([
        (7, 0, 7, 71),
        (8, 7, 8, 81),
        # no frame 9 row anywhere
        (10, 8, 10, 101),   # frame 8's only child jumps straight to frame 10
        (11, 10, 11, 111),
    ])
    result = walk_descendants_to_frames(df, day0_frame=7, target_frames=[7, 8, 9, 10, 11])

    assert set(result['frame']) == {7, 8, 10, 11}, (
        f"frame 9 is globally missing, so it must simply never appear - got {sorted(result['frame'])}"
    )
    assert not df['frame'].eq(9).any(), "sanity check: this df really has no frame-9 row at all"
    print("PASS: a target-frame list that includes a globally-missing frame (9) walks through it with no special-casing needed")


def test_day0_cell_that_divides_immediately_resolves_only_day0_frame():
    # day0 cell divides going straight into day0_frame+1 - only
    # day0_frame itself (the day-0 cell's own row) resolves
    df = make_df([
        (7, 0, 7, 71),
        (20, 7, 8, 20),
        (21, 7, 8, 21),
    ])
    result = walk_descendants_to_frames(df, day0_frame=7, target_frames=[7, 8, 9, 10, 11])
    assert set(result['frame']) == {7}
    print("PASS: a day-0 cell that divides immediately after day 0 resolves only day0_frame itself")


def test_day0_node_ids_restricts_which_day0_cells_are_walked():
    df = make_df([
        (1, 0, 1, 11), (2, 1, 2, 12), (3, 2, 3, 13),   # lineage A -> day0 node 1
        (4, 0, 1, 14), (5, 4, 2, 15), (6, 5, 3, 16),   # lineage B -> day0 node 4
    ])
    result = walk_descendants_to_frames(df, day0_frame=1, target_frames=[1, 2], day0_node_ids=[1])
    assert set(result['day0_node_id']) == {1}, "lineage B's day0 cell (node 4) must be excluded when not requested"
    print("PASS: day0_node_ids restricts the walk to only the requested day-0 cells")


def test_duplicate_node_id_raises():
    df = make_df([(1, 0, 1, 11), (1, 0, 1, 12)])
    try:
        walk_descendants_to_frames(df, day0_frame=1, target_frames=[1])
    except AssertionError as e:
        assert 'duplicate node_id' in str(e)
        print("PASS: a duplicate node_id raises clearly instead of silently picking one row")
        return
    raise AssertionError("expected a duplicate node_id to raise")


def test_target_frame_before_day0_frame_raises():
    df = make_df([(1, 0, 3, 11)])
    try:
        walk_descendants_to_frames(df, day0_frame=3, target_frames=[1, 3])
    except AssertionError as e:
        assert 'target frame' in str(e)
        print("PASS: a target frame < day0_frame raises clearly")
        return
    raise AssertionError("expected a target frame < day0_frame to raise")


if __name__ == '__main__':
    test_simple_chain_resolves_every_target_frame()
    test_division_ends_the_track_but_keeps_the_row_it_happened_at()
    test_tracking_gap_ends_the_track_from_there_on()
    test_long_non_dividing_lineage_resolves_every_frame()
    test_missing_frame_is_simply_never_produced_and_doesnt_break_the_walk()
    test_day0_cell_that_divides_immediately_resolves_only_day0_frame()
    test_day0_node_ids_restricts_which_day0_cells_are_walked()
    test_duplicate_node_id_raises()
    test_target_frame_before_day0_frame_raises()
    print("\nAll tests passed.")
