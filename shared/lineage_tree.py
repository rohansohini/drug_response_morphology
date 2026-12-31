import pandas as pd


class Segment:
    '''
    One uninterrupted stretch of one physical cell's life: from its birth
    (at its parent's division, or this lin_id's first frame) to its own
    next division (or wherever tracking of it ends) - this is what
    "sister"/"cousin" below mean by "cell". A segment typically has
    observations (rows) at several consecutive frames, not just one.

    parent/left_child/right_child link segments into one tree per
    lin_id. A segment with both children set divided; one still being
    None means it hasn't (yet, within the frame range `df` covers).
    '''

    def __init__(self, lin_id: int):
        self.lin_id = lin_id
        self.parent = None
        self.left_child = None
        self.right_child = None
        self.observations: list[tuple[int, int]] = []   # (frame, pixel_id)


def build_segments(df: pd.DataFrame) -> list[Segment]:
    '''
    Reconstruct every division tree in `df` as Segment objects, one tree
    per lin_id (sister/cousin relationships never cross between
    different lin_ids, so each is built independently).

    Mirrors how daughters are told apart from simple frame-to-frame
    continuation: node_id/pred_node_id chain ONE ROW PER (cell, frame) -
    a row's pred_node_id is the node_id of the SAME physical cell's row
    at the previous frame, except at division, where the mother's final
    node_id becomes the pred_node_id of BOTH daughters' first rows.  So
    a node_id referenced as pred_node_id by exactly one later row is a
    plain continuation (same segment); referenced by exactly two is a
    division (two new segments, linked as left_child/right_child).

    pred_node_id == 0 means "no known predecessor row" - either this is
    lin_id's very first frame, or (per this repo's own reference
    implementation, dataFunctions.py's sixth_step) a tracking gap
    further into the movie. EACH such row starts its OWN new,
    disconnected segment (parent=None) - a lin_id can therefore have
    more than one topmost (parentless) segment if tracking gaps occur,
    which find_relative_pairs/_descendants_at_depth handle fine (they
    only ever walk left_child/right_child, never assume a single root).
    This used to fold every pred_node_id==0 row into one shared segment
    regardless of frame - harmless for a gap row that never divides
    again, but if it DOES go on to divide, its two new children got
    silently attached to that shared segment instead of to a segment of
    their own, which could fabricate a sister pair between a mother and
    her own daughter while losing the real sister pair. See
    test_lineage_tree.py's own regression test for a worked example.

    Inputs:
        df: must have columns [lin_id, frame, node_id, pred_node_id,
            pixel_id] - e.g. a drug condition's {drug}_metadata.csv
            (restrict to has_mask=True first if that's what the caller
            wants; this function doesn't filter on it itself)
    Outputs:
        segments: every Segment across every lin_id in `df`, flattened
                  into one list (each still tags its own lin_id)
    '''
    segments = []
    for lin_id, lin_df in df.groupby('lin_id'):
        segments.extend(_build_one_tree(lin_id, lin_df))
    return segments


def _build_one_tree(lin_id, lin_df: pd.DataFrame) -> list[Segment]:
    # how many later rows reference each node_id as their own
    # pred_node_id - 1 means a plain continuation, 2 means a division;
    # pred_node_id == 0 rows are excluded here (handled as "root" below,
    # never as someone's division target)
    child_counts = lin_df.loc[lin_df['pred_node_id'] != 0, 'pred_node_id'].value_counts()

    too_many = child_counts[child_counts > 2]
    assert too_many.empty, (
        f"lin_id {lin_id}: node_id(s) {too_many.index.tolist()} are the pred_node_id of more "
        f"than 2 rows - a division producing more than 2 daughters isn't supported"
    )

    node_to_segment: dict[int, Segment] = {}
    segments = []

    for row in lin_df.sort_values('frame').itertuples():
        if row.pred_node_id == 0:
            # a fresh, disconnected segment every time - not reused across
            # rows - since each pred_node_id==0 row is either lin_id's one
            # true first frame, or a DIFFERENT physical cell whose own
            # tracking link back to its real predecessor just couldn't be
            # resolved (see this function's own docstring)
            new_segment = Segment(lin_id)
            new_segment.observations.append((row.frame, row.pixel_id))
            node_to_segment[row.node_id] = new_segment
            segments.append(new_segment)
            continue

        parent_segment = node_to_segment.get(row.pred_node_id)
        assert parent_segment is not None, (
            f"lin_id {lin_id}: row at frame {row.frame} (node_id {row.node_id}) references "
            f"pred_node_id {row.pred_node_id}, which no earlier-frame row provided - rows must "
            f"be processable in frame order, with a predecessor appearing before its successor"
        )

        if child_counts.get(row.pred_node_id, 0) == 1:
            parent_segment.observations.append((row.frame, row.pixel_id))
            node_to_segment[row.node_id] = parent_segment
        else:
            new_segment = Segment(lin_id)
            new_segment.parent = parent_segment
            new_segment.observations.append((row.frame, row.pixel_id))
            if parent_segment.left_child is None:
                parent_segment.left_child = new_segment
            else:
                # a division producing a third daughter would land here -
                # child_counts' own assertion above already rules this out
                # for a single node_id's pred_node_id, but this still
                # guards against a parent_segment somehow acquiring a
                # third child some other way, rather than silently
                # overwriting (and so losing) its real second child
                assert parent_segment.right_child is None, (
                    f"lin_id {lin_id}: segment (observations starting at frame "
                    f"{parent_segment.observations[0][0]}) already has two children - "
                    f"about to silently overwrite the second one with a third"
                )
                parent_segment.right_child = new_segment
            node_to_segment[row.node_id] = new_segment
            segments.append(new_segment)

    return segments


def _descendants_at_depth(segment: Segment, depth: int) -> list[Segment]:
    '''
    Every segment reached by exactly `depth` divisions below `segment`
    (depth=0 is `segment` itself). Stops wherever a branch hasn't
    divided that many more times (yet, within the frame range the tree
    was built from) and contributes nothing from that branch, rather
    than erroring - "hasn't divided enough times yet" is the expected
    case for a branch observed near the edge of a frame window, not a
    bug.
    '''
    if depth == 0:
        return [segment]
    descendants = []
    for child in (segment.left_child, segment.right_child):
        if child is not None:
            descendants.extend(_descendants_at_depth(child, depth - 1))
    return descendants


def find_relative_pairs(segments: list[Segment], degree: int) -> list[tuple[Segment, Segment]]:
    '''
    Every pair of segments that share a common ancestor exactly `degree`
    generations back, reached via the ancestor's TWO DIFFERENT children
    (not nested within one side - that would make them parent/child or
    aunt/niece, not same-generation relatives). Generalizes
    find_sister_pairs (degree=1: common parent) and find_cousin_pairs
    (degree=2: common grandparent) to arbitrarily distant relatives
    (degree=3: common great-grandparent, i.e. "second cousins"; etc).

    A grandparent (or further ancestor) whose two sides divided at
    different frames, or different numbers of times so far, still
    contributes whatever pairs both sides actually have at this depth -
    relatives are never required to share a frame or a generation count
    in wall-clock time, only in tree topology.

    Inputs:
        segments: from build_segments (or any subset/pool of trees -
                 relatives are found purely from each segment's own
                 left_child/right_child, so trees never interfere)
        degree:   generations back to the shared ancestor (>= 1; 1 is
                 sisters, the shallowest possible relationship)
    Outputs:
        pairs: [(relative_a, relative_b), ...] - every cross-combination
               of the ancestor's left-side degree-(degree-1) descendants
               with its right-side ones (up to 4 at degree=2, more at
               higher degrees if more branches survived that deep)
    '''
    assert degree >= 1, f"degree must be >= 1 (got {degree}) - degree 1 (sisters) is the shallowest relationship"

    pairs = []
    for s in segments:
        if s.left_child is None or s.right_child is None:
            continue
        left_descendants  = _descendants_at_depth(s.left_child, degree - 1)
        right_descendants = _descendants_at_depth(s.right_child, degree - 1)
        for a in left_descendants:
            for b in right_descendants:
                pairs.append((a, b))
    return pairs


def find_sister_pairs(segments: list[Segment]) -> list[tuple[Segment, Segment]]:
    '''
    Every pair of segments born from the same division - i.e. every
    segment with both children present contributes exactly one pair.
    See find_relative_pairs (degree=1) for the general case.

    Inputs:
        segments: from build_segments (or any subset/pool of trees -
                 sisters are found purely from each segment's own
                 left_child/right_child, so trees never interfere)
    Outputs:
        pairs: [(left_child, right_child), ...]
    '''
    return find_relative_pairs(segments, degree=1)


def find_cousin_pairs(segments: list[Segment]) -> list[tuple[Segment, Segment]]:
    '''
    Every pair of segments whose PARENTS were sisters (same
    grandparent, different parents) - i.e. both of a division's two
    children must themselves have gone on to divide; every cross
    between one side's children and the other's counts (up to 4 pairs
    per grandparent). See find_relative_pairs (degree=2) for the
    general case.

    Inputs:
        segments: from build_segments
    Outputs:
        pairs: [(cousin_a, cousin_b), ...]
    '''
    return find_relative_pairs(segments, degree=2)


def find_parent_child_pairs(segments: list[Segment]) -> list[tuple[Segment, Segment]]:
    '''
    Every (parent, child) pair from a division - the dividing segment
    paired separately with EACH of its two daughters (two pairs per
    division, not one, the same one-division-worth-of-pairs convention
    find_sister_pairs uses - except here the parent is kept on its own
    side rather than paired against itself). Unlike every find_*_pairs
    above, this is a one-generation-apart relationship, not a
    same-generation one - see canonical_parent_child_index_pairs for the
    null-matching convention that difference requires.

    Inputs:
        segments: from build_segments
    Outputs:
        pairs: [(parent, left_child), (parent, right_child), ...]
    '''
    pairs = []
    for s in segments:
        if s.left_child is None or s.right_child is None:
            continue
        pairs.append((s, s.left_child))
        pairs.append((s, s.right_child))
    return pairs


def observations_in_range(segment: Segment, frame_range: tuple[int, int], label_to_index: dict) -> list[int]:
    '''
    A segment's own (frame, pixel_id) observations, restricted to a
    frame range AND to whichever ones actually got a CAJAL embedding -
    returned as indices into the distance matrix label_to_index was
    built from.

    Inputs:
        segment:        a Segment (from build_segments, or one of
                        find_relative_pairs' returned pair members)
        frame_range:    (lo, hi) frame numbers, inclusive
        label_to_index: {(frame, pixel_id): row/col index into a CAJAL
                        distance matrix} - e.g. built from
                        shared.cajal.embed.load_distance_matrix's
                        labels via shared.load_data.parse_label
    Outputs:
        indices: distance-matrix indices for this segment's own
                 observations within frame_range that survived CAJAL
                 subsampling
    '''
    lo, hi = frame_range
    return [
        label_to_index[(frame, pixel_id)]
        for frame, pixel_id in segment.observations
        if lo <= frame <= hi and (frame, pixel_id) in label_to_index
    ]


def real_index_pairs(pairs: list[tuple[Segment, Segment]], frame_range: tuple[int, int],
                      label_to_index: dict) -> list[tuple[int, int]]:
    '''
    Every (index_a, index_b) cross-combination of a surviving
    observation from one side of a relative pair (e.g. from
    find_relative_pairs) with a surviving observation from the other -
    every combination available, not just one per pair, since relatives
    are not required to share a frame (one side's own track can run
    longer than the other's; a cousin pair's parents, or a deeper
    ancestor's two sides, can divide at different times).

    Inputs:
        pairs:          [(segment_a, segment_b), ...] - e.g. from
                        find_relative_pairs
        frame_range:    (lo, hi) frame numbers, inclusive
        label_to_index: see observations_in_range
    Outputs:
        index_pairs: [(i, j), ...] indices into the distance matrix
                     label_to_index was built from
    '''
    index_pairs = []
    for segment_a, segment_b in pairs:
        idx_a = observations_in_range(segment_a, frame_range, label_to_index)
        idx_b = observations_in_range(segment_b, frame_range, label_to_index)
        index_pairs.extend((i, j) for i in idx_a for j in idx_b)
    return index_pairs


def build_group_by_cell(df: pd.DataFrame, column: str) -> dict[tuple[int, int], object]:
    '''
    Every tracked cell's own value in `column` (e.g. 'm_label', the
    dying/persister/proliferator fate classification from
    process_imaging_data/pipeline/append_labels.py), keyed by
    (frame, pixel_id) - for use as canonical_index_pairs'/
    pool_by_frame_and_age's own group_by_cell, to additionally match the
    null on this category, not just frame and age (see
    pool_by_frame_and_age's own docstring for why: the same
    frame/age confound logic applies to ANY category that's both
    heritable along a lineage and correlated with morphology - fate
    class is a plausible one, since m_label is assigned once per day-0
    cell and then propagated to every one of its own descendants, so
    siblings/cousins are far more likely to share a fate than two random
    cells are, and a dying/persisting/proliferating cell plausibly looks
    different to begin with).

    NaN (e.g. m_label before a condition's own day0_frame - see
    append_labels.py - fate isn't classified yet) is normalized to one
    consistent sentinel (None) rather than passed through as a raw NaN
    float - float('nan') != float('nan'), which would otherwise put
    every unclassified cell in its own one-cell bucket instead of
    grouping them together with each other.

    Inputs:
        df:     a condition's full per-cell metadata (e.g. the DataFrame
                build_segments/build_age_by_cell were themselves built
                from) - must have `column` plus [frame, pixel_id]
        column: the column to group by (e.g. 'm_label')
    Outputs:
        group_by_cell: {(frame, pixel_id): value}, NaN normalized to None
    '''
    return {
        (frame, pixel_id): (None if pd.isna(value) else value)
        for frame, pixel_id, value in zip(df['frame'], df['pixel_id'], df[column])
    }


def canonical_pair_observation(segment: Segment, frame_range: tuple[int, int], label_to_index: dict,
                                group_by_cell: dict | None = None, use_latest: bool = False):
    '''
    This segment's own EARLIEST surviving (frame, age, group,
    distance-matrix index) observation within frame_range - or None if
    it has no surviving observation in range at all. With use_latest=True,
    returns its LATEST surviving observation instead (e.g. a mother's own
    last tracked frame before dividing, for canonical_parent_child_index_pairs -
    every other caller here wants the earliest, the shared convention
    every same-generation relative pair below relies on).

    "age" is how many frames old this physical cell is AT that
    observation, counted from its own birth (segment.observations[0][0]
    - either this lin_id's true first frame, or the frame of the
    division/gap that started this segment - see build_segments). Since
    segment.observations is chronological, the earliest surviving frame
    is usually also age 0 (the cell was imaged right at its own birth);
    it's only older when frame_range's own lower bound cuts off the
    segment's true birth frame. Used by canonical_index_pairs to
    AGE-MATCH each pair's own null, not just frame-match it - see that
    function's own docstring for why frame alone isn't enough.

    "group" is this same observation's own value from `group_by_cell`
    (e.g. its m_label fate class, from build_group_by_cell) - None (the
    default) if group_by_cell isn't given at all, meaning "don't match
    the null on anything beyond frame and age".

    segment.observations is built in chronological order (see
    build_segments), so the first entry that both falls in frame_range
    and has a CAJAL embedding is the earliest one - used by
    canonical_index_pairs to collapse each relative pair down to exactly
    ONE real observation (see that function's own docstring for why).

    Inputs:
        segment, frame_range, label_to_index: see observations_in_range
        group_by_cell: optional {(frame, pixel_id): value} from
                       build_group_by_cell - every (frame, pixel_id) in
                       label_to_index must have an entry here too (same
                       requirement as age_by_cell), if given
        use_latest:    False (default): earliest surviving observation.
                       True: latest surviving observation instead.
    Outputs:
        (frame, age, group, index), or None if nothing in segment.observations survives
    '''
    lo, hi = frame_range
    birth_frame = segment.observations[0][0]
    observations = reversed(segment.observations) if use_latest else segment.observations
    for frame, pixel_id in observations:
        if lo <= frame <= hi and (frame, pixel_id) in label_to_index:
            cell = (frame, pixel_id)
            group = group_by_cell[cell] if group_by_cell is not None else None
            return frame, frame - birth_frame, group, label_to_index[cell]
    return None


def canonical_index_pairs(pairs: list[tuple[Segment, Segment]], frame_range: tuple[int, int],
                           label_to_index: dict, group_by_cell: dict | None = None,
                           ) -> list[tuple[int, int, int, int, int, int, object, object, int]]:
    '''
    One (index_a, index_b, frame_a, frame_b, age_a, age_b, group_a,
    group_b, lin_id) per TRUE relative pair - each side's own EARLIEST
    surviving observation within frame_range, NOT every surviving frame
    combination the way real_index_pairs returns them.

    This matters for significance testing: real_index_pairs turns one
    true relationship observed across several frames each into every
    cross-combination - a sister pair surviving in 3 frames each becomes
    9 "pairs" - and a one-sided Mann-Whitney U test assumes every pair
    fed into it is an independent observation. They aren't: it's the
    same relationship measured several times, not several different
    relationships. A simulation (fake, genuinely-unrelated sisters) found
    this inflated the false-positive rate well above its nominal level.
    Collapsing to ONE real observation per true pair removes that
    inflation at the source. (real_index_pairs itself is still correct
    for what IT'S for - showing which frames a relationship survived in
    - just not as a set of independent test observations.)

    frame_a/frame_b, age_a/age_b, and group_a/group_b are returned
    alongside each pair's own indices so the null this gets compared
    against can be matched to each pair on ALL THREE (see
    shared/pair_similarity.py's pair_distance_permutation_test):
      - FRAME: without this, a null pooled from any frame in the window
        would let any shared drift in morphology over time (plausible
        across an 11-frame drug-response window) masquerade as a
        relatedness signal, since a real pair is never farther apart in
        time than its own two canonical frames.
      - AGE (frames since each side's own last division/gap, see
        canonical_pair_observation): a sister pair's canonical
        observation is usually right at their shared division (age 0
        for both), but a frame-matched null drawn from "everyone in that
        frame" mixes in cells at every OTHER age since their own last
        division. If morphology drifts with age-since-division (cells
        right after dividing can look different from ones that divided
        a while ago), sisters being age-synchronized - with no real
        inherited similarity at all - would still look more alike than
        a random, age-mixed pair from the same frame. Matching the null
        on age too removes that at the source, the same way frame-
        matching removes the shared-drift-over-time confound.
      - GROUP (only when group_by_cell is given - e.g. m_label fate
        class): the same shape of confound as age, for any category
        that's both heritable along a lineage AND correlated with
        morphology. m_label is assigned once per day-0 cell and
        propagated to every descendant, so sisters/cousins are far more
        likely to share a fate than two random cells drawn from the
        same frame and age are - without matching on it too, a real
        fate-morphology relationship (e.g. dying cells looking
        different) would masquerade as a lineage-relatedness signal.
        group_by_cell is None by default, meaning no group-matching at
        all (every cell shares one implicit group); every call site here
        always returns a group_a/group_b pair in the tuple either way,
        just both None when group_by_cell wasn't given.

    lin_id is also carried along (both sides of a relative pair always
    share one, by construction) so pairs can be grouped by lineage tree
    for a cluster-level bootstrap (see
    shared/pair_similarity.py's bootstrap_cluster_effect_size) - pairs
    from the same tree share ancestry and aren't independent of each
    other either, which a plain per-pair test doesn't account for.

    A pair missing a surviving observation on either side (frame_range
    excludes it, or it never got CAJAL-sampled) is dropped entirely.

    Inputs:
        pairs:          [(segment_a, segment_b), ...] - e.g. from find_relative_pairs
        frame_range:    (lo, hi) frame numbers, inclusive
        label_to_index: see observations_in_range
        group_by_cell:  optional, see canonical_pair_observation
    Outputs:
        index_pairs: [(index_a, index_b, frame_a, frame_b, age_a, age_b,
                     group_a, group_b, lin_id), ...] - one entry per
                     relationship with a surviving observation on both sides
    '''
    index_pairs = []
    for segment_a, segment_b in pairs:
        obs_a = canonical_pair_observation(segment_a, frame_range, label_to_index, group_by_cell)
        obs_b = canonical_pair_observation(segment_b, frame_range, label_to_index, group_by_cell)
        if obs_a is None or obs_b is None:
            continue
        frame_a, age_a, group_a, idx_a = obs_a
        frame_b, age_b, group_b, idx_b = obs_b
        assert segment_a.lin_id == segment_b.lin_id, "a relative pair must never cross between two different lin_ids"
        index_pairs.append((idx_a, idx_b, frame_a, frame_b, age_a, age_b, group_a, group_b, segment_a.lin_id))
    return index_pairs


def canonical_parent_child_index_pairs(pairs: list[tuple[Segment, Segment]], frame_range: tuple[int, int],
                                        label_to_index: dict, group_by_cell: dict | None = None,
                                        ) -> list[tuple[int, int, int, int, int, int, object, object, int]]:
    '''
    Same output shape as canonical_index_pairs, but for PARENT-CHILD
    pairs (from find_parent_child_pairs). Every same-generation relative
    pair above collapses BOTH sides to their own earliest surviving
    observation, since the two sides are meant to be compared at a
    shared frame (e.g. right at a division, age 0 for both). A
    parent-child pair is inherently cross-frame instead - a mother's
    morphology is only meaningful right before SHE divides, not right
    after - so side A (the parent) here takes its own LATEST surviving
    observation in frame_range instead (its last tracked frame before
    dividing), while side B (the child) still takes its own earliest, same
    as every other relationship.

    This still plugs straight into pair_distance_permutation_test/
    bootstrap_fold_change unchanged: those already draw each side's own
    null from its own (frame, age, group) bucket independently, which
    already handles two sides landing in different buckets (e.g. cousins
    whose parents divided at different frames) - a parent and child
    simply always differ on both frame and age, not just sometimes. See
    tests/shared/test_lineage_tree.py's cross-frame bias check for
    confirmation this introduces no spurious signal on its own.

    Inputs:
        pairs:          [(parent_segment, child_segment), ...] - e.g. from find_parent_child_pairs
        frame_range:    (lo, hi) frame numbers, inclusive
        label_to_index: see observations_in_range
        group_by_cell:  optional, see canonical_pair_observation
    Outputs:
        index_pairs: [(index_parent, index_child, frame_parent, frame_child,
                     age_parent, age_child, group_parent, group_child, lin_id), ...]
    '''
    index_pairs = []
    for parent_segment, child_segment in pairs:
        obs_parent = canonical_pair_observation(parent_segment, frame_range, label_to_index, group_by_cell, use_latest=True)
        obs_child  = canonical_pair_observation(child_segment, frame_range, label_to_index, group_by_cell, use_latest=False)
        if obs_parent is None or obs_child is None:
            continue
        frame_parent, age_parent, group_parent, idx_parent = obs_parent
        frame_child, age_child, group_child, idx_child = obs_child
        assert parent_segment.lin_id == child_segment.lin_id, "a parent-child pair must never cross between two different lin_ids"
        index_pairs.append((idx_parent, idx_child, frame_parent, frame_child, age_parent, age_child,
                             group_parent, group_child, parent_segment.lin_id))
    return index_pairs


def build_age_by_cell(segments: list[Segment]) -> dict[tuple[int, int], int]:
    '''
    Every tracked cell's own age (frames since its segment's birth - see
    canonical_pair_observation) at every frame it was observed in,
    keyed by (frame, pixel_id) - covers the WHOLE population `segments`
    was built from (build_segments), not just cells that end up in a
    sister/cousin pair, since the age-matched null (pool_by_frame_and_age)
    needs to bucket EVERY candidate null cell by its own age too.

    Inputs:
        segments: from build_segments - every segment across every
                  lin_id, so every tracked (frame, pixel_id) is covered
                  exactly once (each belongs to exactly one segment)
    Outputs:
        age_by_cell: {(frame, pixel_id): age}
    '''
    age_by_cell: dict[tuple[int, int], int] = {}
    for segment in segments:
        birth_frame = segment.observations[0][0]
        for frame, pixel_id in segment.observations:
            age_by_cell[(frame, pixel_id)] = frame - birth_frame
    return age_by_cell


def pool_by_frame_and_age(label_to_index: dict, frame_range: tuple[int, int],
                           age_by_cell: dict[tuple[int, int], int],
                           group_by_cell: dict | None = None) -> dict[tuple, list[int]]:
    '''
    Every CAJAL-embedded cell within a frame range, grouped by its own
    (frame, age-since-its-last-division, group) - an AGE-AND-FRAME-
    MATCHED (and, if group_by_cell is given, additionally GROUP-matched
    - e.g. by m_label fate class, see build_group_by_cell and
    canonical_index_pairs' own docstring for why) null (see
    pair_distance_permutation_test) is drawn one bucket at a time from
    this, rather than pool_by_frame's frame-only buckets (which mix
    cells of every age together) or pool_in_range's single frame-and-
    age-agnostic pool.

    group_by_cell is None by default, meaning "don't additionally
    stratify by any group" - every bucket key's own group is then just
    None for every cell, so this behaves exactly like bucketing on
    (frame, age) alone.

    Inputs:
        label_to_index: see observations_in_range
        frame_range:    (lo, hi) frame numbers, inclusive
        age_by_cell:    from build_age_by_cell, built from the SAME
                        lineage tree label_to_index's cells were tracked
                        in - every (frame, pixel_id) in label_to_index
                        must have an entry here (asserted below)
        group_by_cell:  optional, from build_group_by_cell, same
                        coverage requirement as age_by_cell if given
    Outputs:
        {(frame, age, group): [idx, ...]} - every embedded cell's
        distance-matrix index, grouped by (frame, age, group) (group is
        always None if group_by_cell wasn't given), restricted to frame_range
    '''
    lo, hi = frame_range
    by_frame_age: dict[tuple, list[int]] = {}
    for (frame, pixel_id), idx in label_to_index.items():
        if lo <= frame <= hi:
            cell = (frame, pixel_id)
            assert cell in age_by_cell, (
                f"(frame, pixel_id) {cell} is in label_to_index (CAJAL-embedded) but has no entry in "
                f"age_by_cell - it must come from a different lineage tree/tracking run than the one "
                f"build_age_by_cell's segments were built from"
            )
            group = None
            if group_by_cell is not None:
                assert cell in group_by_cell, (
                    f"(frame, pixel_id) {cell} is in label_to_index (CAJAL-embedded) but has no entry "
                    f"in group_by_cell - it must come from a different lineage tree/tracking run than "
                    f"the one build_group_by_cell's metadata was built from"
                )
                group = group_by_cell[cell]
            by_frame_age.setdefault((frame, age_by_cell[cell], group), []).append(idx)
    return by_frame_age


def pool_in_range(label_to_index: dict, frame_range: tuple[int, int]) -> list[int]:
    '''Every CAJAL-embedded cell (any lineage relationship) within a frame range - a null distribution is drawn from this.'''
    lo, hi = frame_range
    return [idx for (frame, pixel_id), idx in label_to_index.items() if lo <= frame <= hi]
