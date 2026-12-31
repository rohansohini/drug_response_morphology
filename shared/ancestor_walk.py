import pandas as pd

'''
A backward, single-parent walk through a condition's own {drug}_metadata.csv
(node_id/pred_node_id/frame/pixel_id) - for a pre-treatment-baseline
condition (day0_frame != 1), resolving each day-0 cell's OWN ancestor at
an earlier frame, rather than process_imaging_data's append_labels.py
FORWARD walk (day-0 cell -> its descendants, which branches at every
division - see that module's own docstring).

Backward is the easier direction: a cell's pred_node_id is a single
value (one parent), so walking it back one step at a time is a plain
chain lookup, never the division-tree bookkeeping shared/lineage_tree.py
needs for FORWARD sister/cousin relationships (which do branch). That
makes this its own small module rather than an addition to
lineage_tree.py (a different, simpler kind of walk, not a variant of the
tree-building it already does) or lineage_fate.py (which resolves
fate MIXTURES from raw .mat lineage files, a different question
entirely - this module never touches those files at all, only the
already-tidied node_id/pred_node_id/frame/pixel_id metadata columns).
'''


def walk_ancestors_to_frames(df: pd.DataFrame, day0_frame: int, target_frames: list[int],
                              day0_node_ids: list[int] | None = None) -> pd.DataFrame:
    '''
    For each day-0 cell (a df row with frame == day0_frame), walk
    backward via pred_node_id to find that SAME physical lineage's own
    row at each frame in target_frames (every target_frame must be <
    day0_frame - this walk only ever goes backward in time).

    Also returns, at each resolved frame, how many divisions this
    lineage has undergone by that point (n_ancestor_divisions) - a
    byproduct of the same walk, not a second pass: node_id changes at
    EVERY frame transition regardless of division (see
    shared/lineage_tree.py's own docstring), so simply counting
    distinct node_ids visited would just count frames elapsed, not
    divisions. A visited row is instead recognized as a DIVISION's
    daughter specifically when its own pred_node_id is shared by
    exactly 2 children somewhere in `df` (the same child_counts check
    shared.lineage_tree._build_one_tree uses to tell a division from a
    plain continuation) - counted once per division actually crossed
    while walking this one lineage's own single ancestor line backward
    (never double-counted: this walk only ever visits one of the two
    daughters at each division, never both).

    Three real-data situations, all handled without raising:
      - a tracking gap (pred_node_id == 0 before every target_frame is
        resolved): every target_frame earlier than the gap is simply
        absent from this day-0 cell's own output rows, instead of a
        placeholder/NaN row or a crash - the caller excludes that
        (day0_cell, frame) pair from that frame's dataset by construction
        (it never appears in the returned DataFrame at all).
      - a target frame with NO rows anywhere in `df` (e.g.
        vem_1uM_144hrsbefore's frame 6, missing entirely - see
        shared/shape_features.py's own comment on this same dataset):
        needs no special case at all here - the walk still steps
        correctly from whatever frame IS recorded immediately before/
        after the gap (pred_node_id chains across missing frame numbers
        exactly as append_labels.py's own forward walk already does),
        it just never happens to land on that missing frame number, so
        that frame contributes zero rows for every day-0 cell, not an error.
      - a long, single-track lineage that never divides between frame 1
        and day0_frame: walked exactly like any other, just with
        n_ancestor_divisions staying 0 throughout.

    Inputs:
        df:            must have columns [node_id, pred_node_id, frame,
                       pixel_id] - e.g. a condition's own
                       {drug}_metadata.csv (every frame, not pre-filtered
                       to has_mask - a resolved ancestor with no valid
                       mask simply won't have a matching row in that
                       frame's own extracted shape-feature table later,
                       which the caller handles at the JOIN, not here)
        day0_frame:    the frame day-0 cells are read from (e.g.
                       config.CONDITIONS['144hr']['day0_frame'])
        target_frames: frame numbers to resolve each day-0 cell's own
                       ancestor at - every value must be < day0_frame
        day0_node_ids: restrict to these day-0 cells' own node_id values,
                       or None (default) for every row at frame ==
                       day0_frame in df - e.g. an analysis's own cohort
                       (dying/persisting/proliferating subclass already
                       resolved), so this walk isn't spent on day-0 cells
                       the caller will discard anyway
    Outputs:
        ancestors: columns [day0_node_id, frame, ancestor_node_id,
                   pixel_id, n_ancestor_divisions] - one row per
                   (day0_node_id, frame) pair this lineage could actually
                   be traced back to; a pair with no such row means that
                   frame is unresolved for that day-0 cell (see above)
    '''
    assert all(f < day0_frame for f in target_frames), (
        f"every target frame must be strictly before day0_frame ({day0_frame}) - "
        f"got target_frames={target_frames}"
    )
    required_cols = {'node_id', 'pred_node_id', 'frame', 'pixel_id'}
    missing_cols = required_cols - set(df.columns)
    assert not missing_cols, f"df is missing required column(s): {sorted(missing_cols)}"

    dup_nodes = df['node_id'].duplicated().sum()
    assert dup_nodes == 0, (
        f"{dup_nodes} duplicate node_id value(s) in df - node_id must be globally unique "
        f"(one row per (cell, frame)) for a node_id -> row lookup to be unambiguous"
    )

    node_lookup = dict(zip(df['node_id'], zip(df['frame'], df['pred_node_id'], df['pixel_id'])))

    # how many later rows reference each node_id as their own pred_node_id
    # - 2 means that node_id's row was a division (its two daughters'
    # first rows both reference it), 1 a plain continuation - same
    # child_counts check shared.lineage_tree._build_one_tree uses, just
    # computed globally across df rather than per lin_id (node_id is
    # already globally unique, so there's no cross-lineage contamination
    # risk in doing it in one pass)
    child_counts = df.loc[df['pred_node_id'] != 0, 'pred_node_id'].value_counts()

    if day0_node_ids is None:
        day0_node_ids = df.loc[df['frame'] == day0_frame, 'node_id'].tolist()

    target_frame_set = set(target_frames)
    records = []
    for day0_node_id in day0_node_ids:
        assert day0_node_id in node_lookup, f"day0_node_id {day0_node_id} not found in df at all"
        day0_row_frame, cur_pred, _ = node_lookup[day0_node_id]
        assert day0_row_frame == day0_frame, (
            f"day0_node_id {day0_node_id} is at frame {day0_row_frame}, not day0_frame ({day0_frame})"
        )

        # phase 1: walk backward, collecting EVERY row passed through
        # (not just target_frames hits) - a division can happen at a
        # non-target frame and must still count towards a later target
        # frame's own n_ancestor_divisions, so this can't be decided
        # row-by-row while still walking backward (division count must
        # only ever go UP as frame increases, never down, but walking
        # backward visits frames in DECREASING order)
        remaining = set(target_frame_set)
        visited = []   # [(frame, node_id, pixel_id, is_division_daughter), ...], decreasing frame order
        while cur_pred != 0 and remaining:
            if cur_pred not in node_lookup:
                # defensive only - every non-zero pred_node_id is expected
                # to resolve to a real row; treat an unresolvable one the
                # same as a tracking gap (stop walking) rather than crash
                break
            frame, next_pred, pixel_id = node_lookup[cur_pred]

            # this row is one of 2 daughters born from a division
            # (next_pred's row) exactly when next_pred is shared by 2
            # children - a plain continuation row's own pred_node_id is
            # never shared by anyone else, so child_counts.get(...) is 1
            is_division_daughter = child_counts.get(next_pred, 0) == 2
            visited.append((frame, cur_pred, pixel_id, is_division_daughter))

            # frame only ever decreases walking backward (a straight
            # single-parent chain) - any remaining target frame strictly
            # greater than this row's own frame can never be reached from
            # here on (this lineage's own earliest tracked row is already
            # past it), so drop it now instead of looping on a chain that
            # will never produce it
            remaining = {f for f in remaining if f <= frame}
            cur_pred = next_pred

        # phase 2: replay `visited` in CHRONOLOGICAL (ascending frame)
        # order so n_ancestor_divisions accumulates forward in time (by
        # frame N, how many divisions have happened at or before N) -
        # the opposite of the order it was walked in
        n_divisions = 0
        for frame, node_id, pixel_id, is_division_daughter in sorted(visited, key=lambda v: v[0]):
            if is_division_daughter:
                n_divisions += 1
            if frame in target_frame_set:
                records.append((day0_node_id, frame, node_id, pixel_id, n_divisions))

    return pd.DataFrame(records, columns=['day0_node_id', 'frame', 'ancestor_node_id', 'pixel_id', 'n_ancestor_divisions'])
