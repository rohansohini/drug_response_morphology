import pandas as pd

'''
A forward, single-TRACK walk through a condition's own {drug}_metadata.csv
(node_id/pred_node_id/frame/pixel_id) - for each day-0 cell, resolving
that SAME physical cell's own row at each later frame, for as long as it
stays one physical cell - the forward mirror of shared/ancestor_walk.py's
backward single-parent walk, used by
analyses/03_vem_pretreatment/notebooks/04_post_drug_fate_signal.ipynb
instead of that notebook's own 02_predetermination_by_frame.ipynb sibling
(which walks backward, pre-drug, from the same day-0 cohort - see that
module's own docstring for the full contrast with
process_imaging_data/pipeline/append_labels.py's forward walk too).

Forward is the HARDER direction precisely because of the asymmetry
backward never has to deal with: a cell's pred_node_id is a single
value (one parent - walking backward is a plain chain lookup), but a
cell's own node_id can be referenced as pred_node_id by TWO children at
once (a division). append_labels.py's own forward walk embraces that
branching (it needs every descendant, to propagate one day-0 cell's
label onto its whole clonal expansion). This module deliberately does
NOT: it follows one day-0 cell's own SINGLE PHYSICAL TRACK forward -
read "track" as "this one cell, continuously, for as long as it stays
one cell" - and stops the instant that track forks (sees itself
referenced by exactly 2 children) rather than arbitrarily picking one
daughter to keep following (which would silently bias the walk towards
whichever daughter happens to come first in the data) or following both
(which reintroduces exactly the multi-descendant branching problem the
backward design in ancestor_walk.py was built specifically to avoid -
see this module's own walk_descendants_to_frames docstring for exactly
what "track" means here and why dividing cells end up with correspondingly
shorter tracks, not a workaround-worthy bug).

A new, separate module from ancestor_walk.py rather than an addition to
it: that module's own docstring is itself an explicit, deliberate claim
that it holds "a backward, single-parent walk" - stated as what
distinguishes it from every forward-walking alternative already in this
repo (append_labels.py's branching walk). Adding a forward walk directly
into it would make that module's own docstring inaccurate about its one
module, for the sake of sharing very little: the two walks' stopping
conditions, what "divides the track" even means, and what a caller does
with the result, are all different enough (a single parent vs. a child
count that can be 0, 1, or 2) that the two functions below share no
helper code with walk_ancestors_to_frames beyond ordinary DataFrame
plumbing - not a second copy of the same logic in two places, a
genuinely different walk over the same node_id/pred_node_id/frame/
pixel_id columns.
'''


def walk_descendants_to_frames(df: pd.DataFrame, day0_frame: int, target_frames: list[int],
                                day0_node_ids: list[int] | None = None) -> pd.DataFrame:
    '''
    For each day-0 cell (a df row with frame == day0_frame), walk FORWARD
    via the node_id/pred_node_id parent-child adjacency (the same
    adjacency process_imaging_data/pipeline/append_labels.py builds for
    its own forward walk) to find that SAME physical cell's own row at
    each frame in target_frames (every target_frame must be >=
    day0_frame - target_frames may include day0_frame itself, which
    always resolves trivially to the day-0 cell's own row).

    The walk continues from a node to the NEXT frame only while that
    node has been referenced as pred_node_id by EXACTLY 1 later row (a
    plain continuation, the same physical cell one frame later) and
    stops - for THIS day-0 cell, permanently, never resuming later -
    the moment either of two things happens:
      - the node has been referenced by exactly 2 children: this cell
        has DIVIDED. Its own row up to and including the frame it
        divided at is still included in the output (it really was that
        one physical cell up to that point) - but neither daughter is
        ever followed, so no later target_frame produces a row for this
        day-0 cell at all. Tracking BOTH daughters would require picking
        which one "is" the original day-0 cell's fate, an arbitrary
        (and biologically meaningless) choice; tracking one arbitrarily
        would silently bias the sample. Neither is done here - a
        dividing cell's own track simply ends, by design, which is why
        proliferators end up with systematically SHORTER resolved
        tracks than non-dividing persisters/dying cells (an expected,
        reportable asymmetry - see this analysis's own notebook for the
        per-class per-frame counts that make it visible, not something
        this function tries to correct for).
      - the node has been referenced by exactly 0 children: a tracking
        gap (this physical cell's track was lost - segmentation/
        tracking failure, or the movie's own last imaged frame).
        Exactly the same "excluded, not fabricated" handling
        ancestor_walk.py's own backward walk gives an unresolvable
        gap: this day-0 cell simply stops contributing rows from here
        on, rather than a placeholder/NaN row or a crash.
      - (defensive only) the node has been referenced by some OTHER
        number of children (3+) - not expected from real division
        biology, but handled the same as a 0-child gap (stop here)
        rather than assuming which, if any, child to follow.

    A frame with NO rows anywhere in `df` (e.g. a dataset-wide gap, as
    ancestor_walk.py's own module docstring documents for
    vem_1uM_144hrsbefore's frame 6) needs no special case here either:
    the forward walk still steps correctly from whatever frame IS
    recorded immediately after the gap (pred_node_id/node_id chains
    across missing frame numbers exactly as append_labels.py's own
    forward walk already tolerates), it just never happens to land on
    that missing frame number, so that frame contributes zero rows for
    every day-0 cell, not an error.

    Inputs:
        df:            must have columns [node_id, pred_node_id, frame,
                       pixel_id] - e.g. a condition's own
                       {drug}_metadata.csv (every frame, not pre-filtered
                       to has_mask - a resolved descendant with no valid
                       mask simply won't have a matching row in that
                       frame's own extracted shape-feature table later,
                       which the caller handles at the JOIN, not here -
                       same convention as ancestor_walk.py)
        day0_frame:    the frame day-0 cells are read from (e.g.
                       config.CONDITIONS['144hr']['day0_frame'])
        target_frames: frame numbers to resolve each day-0 cell's own
                       descendant at - every value must be >= day0_frame
                       (day0_frame itself is a legal target_frame - see
                       above)
        day0_node_ids: restrict to these day-0 cells' own node_id values,
                       or None (default) for every row at frame ==
                       day0_frame in df
    Outputs:
        descendants: columns [day0_node_id, frame, descendant_node_id,
                     pixel_id, n_descendant_divisions] - one row per
                     (day0_node_id, frame) pair this day-0 cell's own
                     single physical track could actually be traced
                     forward to; a pair with no such row means that
                     frame is unresolved for that day-0 cell (the track
                     had already divided or been lost by then - see
                     above). n_descendant_divisions is included only for
                     structural parity with ancestor_walk.py's own
                     n_ancestor_divisions (so a caller - e.g. this
                     analysis's own division-history baseline - can
                     reuse the exact same code either direction) - by
                     this walk's own stop-at-first-division design it is
                     ALWAYS 0 here: a row only ever appears in this
                     output because its own track had NOT yet divided
                     by that frame (the moment it does, the walk stops
                     for that day-0 cell for good - see above), so this
                     column can never be anything else. That's not a
                     bug to fix: it's an honest, structural consequence
                     of walking one single forward track rather than
                     every descendant, worth stating plainly rather
                     than silently shipping a constant column (see the
                     calling notebook's own markdown for what this
                     means for the division-history baseline there).
    '''
    assert all(f >= day0_frame for f in target_frames), (
        f"every target frame must be at or after day0_frame ({day0_frame}) - "
        f"got target_frames={target_frames} (this walk only ever goes forward)"
    )
    required_cols = {'node_id', 'pred_node_id', 'frame', 'pixel_id'}
    missing_cols = required_cols - set(df.columns)
    assert not missing_cols, f"df is missing required column(s): {sorted(missing_cols)}"

    dup_nodes = df['node_id'].duplicated().sum()
    assert dup_nodes == 0, (
        f"{dup_nodes} duplicate node_id value(s) in df - node_id must be globally unique "
        f"(one row per (cell, frame)) for a node_id -> row lookup to be unambiguous"
    )

    node_lookup = dict(zip(df['node_id'], zip(df['frame'], df['pixel_id'])))

    # forward parent -> children adjacency, across every row regardless of
    # frame gaps - same adjacency append_labels.py's own forward walk
    # builds, just used here to walk ONE single track rather than every
    # descendant at once
    children_of: dict = {}
    for node_id, pred in zip(df['node_id'], df['pred_node_id']):
        if pred != 0:
            children_of.setdefault(pred, []).append(node_id)

    if day0_node_ids is None:
        day0_node_ids = df.loc[df['frame'] == day0_frame, 'node_id'].tolist()

    target_frame_set = set(target_frames)
    max_target_frame = max(target_frames)
    records = []
    for day0_node_id in day0_node_ids:
        assert day0_node_id in node_lookup, f"day0_node_id {day0_node_id} not found in df at all"
        day0_row_frame, _ = node_lookup[day0_node_id]
        assert day0_row_frame == day0_frame, (
            f"day0_node_id {day0_node_id} is at frame {day0_row_frame}, not day0_frame ({day0_frame})"
        )

        current = day0_node_id
        while current is not None:
            frame, pixel_id = node_lookup[current]
            if frame in target_frame_set:
                records.append((day0_node_id, frame, current, pixel_id, 0))
            if frame >= max_target_frame:
                break   # every target frame is already resolved or unreachable from here

            children = children_of.get(current, [])
            if len(children) == 1:
                current = children[0]
            else:
                # 0 children: tracking gap. 2 children: divided - this
                # cell's own single track ends here either way, never
                # fabricated/guessed past this point (3+ is the same
                # defensive stop as 0 - see this function's own docstring)
                break

    return pd.DataFrame(records, columns=['day0_node_id', 'frame', 'descendant_node_id', 'pixel_id', 'n_descendant_divisions'])
