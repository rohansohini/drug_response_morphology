import numpy as np
import pandas as pd

###### Glue logic shared between this analysis's two notebooks and its
#  own regression tests (tests/analyses/06_basic_shape_features/) - every
#  other analysis in this repo keeps its own analysis-specific glue
#  (e.g. select_cells.py) in a plain importable module rather than
#  inline in a notebook cell specifically so it CAN be unit-tested; this
#  module follows that same convention for the two pieces of glue in
#  this analysis whose correctness is NOT already covered by a test on
#  the shared/ functions they call:
#    - notebooks/01_morphology_predicts_fate.ipynb: the merge that
#      builds a row-aligned (cell_order, mixture) pair from frame-1
#      metadata + per-lineage fate percentages (build_cell_order_and_mixture).
#    - notebooks/02_relatedness_by_degree.ipynb: the decision to skip a
#      (condition, feature, degree) combination with too few canonical
#      pairs - storing None rather than crashing or computing a result
#      from too small a sample - and, if not skipped, whether to
#      subsample its canonical pairs down to a tractable count before
#      testing them (build_degree_result).
#  Both notebooks import this module and call straight into it; nothing
#  below is specific to being run from a notebook.


def assert_one_row_per_cell(modality_df: pd.DataFrame, modality: str) -> None:
    '''
    Each (frame, pixel_id) must contribute exactly one row for this
    modality's own extracted shape features - a duplicate would mean
    build_cell_order_and_mixture's eventual .set_index(['frame',
    'pixel_id']) lookup is ambiguous for that cell.
    '''
    dup = modality_df.duplicated(['frame', 'pixel_id'])
    assert not dup.any(), (
        f"[{modality}] {dup.sum()} duplicate (frame, pixel_id) row(s) in the extracted shape "
        f"features - each cell should contribute exactly one row per modality"
    )


def assert_cell_order_covered(cell_order: list[tuple[int, int]], feature_indexed: pd.DataFrame, modality: str) -> None:
    '''Every cell with a resolved fate mixture must also have an extracted shape-feature row.'''
    missing = [cell for cell in cell_order if cell not in feature_indexed.index]
    assert not missing, (
        f"[{modality}] {len(missing)} frame-1 cell(s) with a resolved fate mixture (e.g. "
        f"{missing[:5]}) have no extracted shape feature row - re-run main.py, or check that "
        f"the shape-feature CSV is up to date"
    )


def build_cell_order_and_mixture(metadata: pd.DataFrame, fate_pct: pd.DataFrame, pct_cols: list[str],
                                  ) -> tuple[list[tuple[int, int]], np.ndarray, pd.DataFrame, int]:
    '''
    THE alignment-critical step notebooks/01_morphology_predicts_fate.ipynb
    depends on: merge frame-1 cell metadata with each lineage's own
    resolved fate-mixture percentages (keyed by lin_id), drop any cell
    whose lineage has no mixture to predict, and return `cell_order`/
    `mixture` as one row-aligned pair - row i of `mixture` is always
    `cell_order[i]`'s OWN fate mixture, however `metadata` and
    `fate_pct` happened to be stored/sorted before this call.

    This works regardless of either input's own storage order because:
      - the merge is a LEFT merge keyed on `lin_id` (`validate=
        'one_to_one'` - each frame-1 cell's lin_id is already asserted
        unique below, so this can never silently fan out one metadata
        row into several merged rows), so the merged result's row order
        follows `metadata`'s own order, not `fate_pct`'s;
      - `cell_order`/`mixture` are then both read off that SAME merged
        DataFrame's rows, in the SAME pass, so they can never drift
        apart from each other even if `metadata` or `fate_pct` were
        sorted completely differently going in.
    Every downstream distance matrix (shared.shape_features.
    build_feature_distance_matrix / build_combined_feature_distance_matrix)
    then re-indexes its own feature table by `cell_order`'s (frame,
    pixel_id) keys rather than assuming any particular storage order
    there either - so a cell's shape feature and its own fate mixture
    stay correctly paired through the whole pipeline, not just here.

    Inputs:
        metadata: frame-1 cell metadata, one row per cell, with
                  `lin_id`/`frame`/`pixel_id` columns
        fate_pct: per-lineage fate percentages, with `lin_id` + pct_cols
                  (e.g. from shared.lineage_fate.compute_frame1_fate_percentages)
        pct_cols: the fate-percentage column names, e.g.
                  ['pct_dying', 'pct_persisting', 'pct_slow_prolif', 'pct_fast_prolif']
    Outputs:
        cell_order: [(frame, pixel_id), ...], one entry per surviving
                    cell, in `merged`'s own row order
        mixture:    (len(cell_order), len(pct_cols)) array - row i is
                    cell_order[i]'s own fate mixture
        merged:     the filtered, merged DataFrame itself (every
                    original metadata column plus pct_cols)
        n_dropped:  how many of metadata's own rows had no resolved
                    mixture (lineage died before day 0) and were dropped
    '''
    dup_lin = metadata.loc[metadata['lin_id'].duplicated(keep=False), 'lin_id']
    assert dup_lin.empty, (
        f"{dup_lin.nunique()} lin_id value(s) shared by more than one frame-1 cell "
        f"(e.g. {sorted(dup_lin.unique().tolist())[:10]}) - each frame-1 cell must have a unique "
        f"lin_id before its fate mixture is merged in"
    )
    merged = metadata.merge(fate_pct, on='lin_id', how='left', validate='one_to_one')

    keep = merged[pct_cols[0]].notna().to_numpy()
    n_dropped = int((~keep).sum())
    merged = merged[keep].reset_index(drop=True)

    cell_order = list(zip(merged['frame'], merged['pixel_id']))
    mixture = merged[pct_cols].to_numpy()
    return cell_order, mixture, merged, n_dropped


def build_degree_result(condition: str, modality: str, feature: str, degree: int,
                         canonical_pairs: list[tuple[int, int, int, int, int, int, int]], min_pairs_per_degree: int,
                         dist_matrix: np.ndarray, pool_by_frame_and_age_dict: dict,
                         n_null_per_pair: int, test_seed: int, n_bootstrap: int, bootstrap_seed: int,
                         max_pairs: int, pair_sample_seed: int) -> dict:
    '''
    THE threshold-check AND compute-cap notebooks/02_relatedness_by_degree.ipynb
    depends on: decide whether this (condition, modality, feature,
    degree) combination has enough canonical pairs to test at all
    (n_pairs_available >= min_pairs_per_degree), and either skip it -
    every result field explicitly `None`, so
    shared.pair_similarity.plot_fold_change_by_degree plots it as a gap
    rather than a misleading zero/real value - or, if not skipped,
    randomly subsample its canonical pairs down to `max_pairs` (only
    when there are more available than that) before running the real
    permutation test + tree-level bootstrap fold-change on whichever
    pairs resulted - a compute-cost cap, not a statistical correction:
    see config.MAX_PAIRS_PER_COMBINATION's own comment for why a
    full-timecourse, full-population run can surface far more canonical
    pairs (especially at degree=1) than bootstrap_fold_change can afford
    to redraw a null for on every one of n_bootstrap resamples.

    `canonical_pairs` is taken in ALREADY COMPUTED (e.g. from
    shared.lineage_tree.canonical_index_pairs), rather than computed
    inside this function from raw segment pairs - so this function's own
    job is strictly the threshold/subsample decisions plus the two
    already-tested shared/pair_similarity.py calls, and nothing about
    this function's own correctness depends on shared/lineage_tree.py's
    pair-finding (covered separately by tests/shared/test_lineage_tree.py).

    Inputs:
        condition, modality, feature, degree: tags carried straight into
                                              the output dict, not used
                                              for any decision here
        canonical_pairs:        this (condition, feature, degree)'s own
                                canonical pairs (the TRUE, full set -
                                subsampling, if any, happens inside this
                                function, not before it)
        min_pairs_per_degree:   config.MIN_PAIRS_PER_DEGREE - compared
                                against the ORIGINAL, pre-subsample pair
                                count, never a post-cap count, so a
                                combination with plenty of real pairs is
                                never skipped just because it's about to
                                be capped for compute reasons
        dist_matrix:            this (condition, modality, feature)'s own
                                distance matrix
        pool_by_frame_and_age_dict, n_null_per_pair, test_seed, n_bootstrap, bootstrap_seed:
            passed straight through to
            shared.pair_similarity.pair_distance_permutation_test /
            bootstrap_fold_change - see those functions' own docstrings
        max_pairs:              config.MAX_PAIRS_PER_COMBINATION - when
                                more canonical pairs are available than
                                this, a random subsample of exactly this
                                many is tested instead of all of them
        pair_sample_seed:       config.PAIR_SAMPLE_SEED - RNG seed for
                                that subsample (reproducible: the same
                                canonical_pairs + pair_sample_seed always
                                yields the same subsample)
    Outputs:
        result: {'condition', 'modality', 'feature', 'degree',
                 'n_pairs_available', 'n_pairs_tested', 'fold_bootstrap',
                 'observed_distances', 'null_distances', 'p_value',
                 'effect_size'} - 'n_pairs_available' is always the TRUE,
                full canonical-pair count; 'n_pairs_tested' is however
                many pairs actually went into the test (equal to
                'n_pairs_available' unless subsampling happened). The
                last five are ALL `None` together when
                n_pairs_available < min_pairs_per_degree, never a partial
                mix of None and a real value, and never a computed value
                based on too few pairs
    '''
    # imported here, not at module level, so this module has no hard
    # dependency on shared/ being importable just to use
    # build_cell_order_and_mixture/assert_* above (e.g. from a plain
    # unit test that only exercises the notebook-1 glue)
    from shared.pair_similarity import pair_distance_permutation_test, bootstrap_fold_change

    n_pairs_available = len(canonical_pairs)

    if n_pairs_available < min_pairs_per_degree:
        return {
            'condition': condition, 'modality': modality, 'feature': feature, 'degree': degree,
            'n_pairs_available': n_pairs_available, 'n_pairs_tested': None, 'fold_bootstrap': None,
            'observed_distances': None, 'null_distances': None,
            'p_value': None, 'effect_size': None,
        }

    if n_pairs_available > max_pairs:
        rng = np.random.default_rng(pair_sample_seed)
        sample_idx = rng.choice(n_pairs_available, size=max_pairs, replace=False)
        tested_pairs = [canonical_pairs[i] for i in sample_idx]
    else:
        tested_pairs = canonical_pairs
    n_pairs_tested = len(tested_pairs)

    observed_distances, null_distances, p_value, effect_size = pair_distance_permutation_test(
        dist_matrix, tested_pairs, pool_by_frame_and_age_dict, n_null_per_pair=n_null_per_pair, seed=test_seed,
    )
    fold_bootstrap = bootstrap_fold_change(
        dist_matrix, tested_pairs, pool_by_frame_and_age_dict, n_null_per_pair=n_null_per_pair,
        n_bootstrap=n_bootstrap, seed=bootstrap_seed,
    )
    return {
        'condition': condition, 'modality': modality, 'feature': feature, 'degree': degree,
        'n_pairs_available': n_pairs_available, 'n_pairs_tested': n_pairs_tested, 'fold_bootstrap': fold_bootstrap,
        'observed_distances': observed_distances, 'null_distances': null_distances,
        'p_value': p_value, 'effect_size': effect_size,
    }


##############################################################################
# notebooks/03_fate_convergence.ipynb's own glue: cross-lineage, fate-
# matched/mismatched pair selection (the opposite inclusion criterion
# from notebook 02's within-lineage relative pairs) and its own
# build_degree_result-reusing result builder.
##############################################################################


def sample_cross_lineage_fate_pairs(idx_list, lin_id_list, fate_list, n_target_per_bucket: int,
                                     seed: int, max_draws_factor: int = 50) -> dict[str, list[tuple[int, int]]]:
    '''
    From one frame's own population, randomly draw DISTINCT cross-lineage
    cell pairs (lin_id_a != lin_id_b), split into 'same_fate'
    (fate_a == fate_b) and 'diff_fate' (fate_a != fate_b), each capped at
    n_target_per_bucket.

    Draws random POSITION pairs directly and discards a same-cell/same-
    lineage/already-seen draw, rather than enumerating the full O(n^2)
    cross product first and subsampling after (build_degree_result's own
    approach above) - workable there only because find_relative_pairs'
    own true relative-pair count is bounded by division events, not by
    the full population size squared, which this frame's own cross
    product would be.

    Inputs:
        idx_list, lin_id_list, fate_list: equal-length sequences, one
            entry per cell in this frame's own population - idx_list's
            values are distance-matrix indices, lin_id_list/fate_list the
            SAME cell's own founding lineage id / eventual-fate subclass
        n_target_per_bucket: how many pairs to try to fill EACH bucket with
        seed: RNG seed
        max_draws_factor: give up filling a bucket after
            max_draws_factor * n_target_per_bucket total draws (a
            degenerate population - e.g. only one lineage, or only one
            fate, left at this frame - can't fill one or both buckets no
            matter how many draws are tried)
    Outputs:
        {'same_fate': [(idx_a, idx_b), ...], 'diff_fate': [(idx_a, idx_b), ...]} -
        either list may be shorter than n_target_per_bucket if the
        population couldn't supply enough (checked by the caller against
        config.MIN_PAIRS_PER_FRAME, same spirit as MIN_PAIRS_PER_DEGREE)
    '''
    n = len(idx_list)
    assert n == len(lin_id_list) == len(fate_list), "idx_list/lin_id_list/fate_list must be the same length"

    buckets: dict[str, list] = {'same_fate': [], 'diff_fate': []}
    if n < 2:
        return buckets
    seen: dict[str, set] = {'same_fate': set(), 'diff_fate': set()}

    idx_arr = np.asarray(idx_list)
    rng = np.random.default_rng(seed)
    max_total_draws = max_draws_factor * n_target_per_bucket
    batch = max(n_target_per_bucket, 256)

    draws_done = 0
    while draws_done < max_total_draws and (
            len(buckets['same_fate']) < n_target_per_bucket or len(buckets['diff_fate']) < n_target_per_bucket):
        pos_a = rng.integers(0, n, size=batch)
        pos_b = rng.integers(0, n, size=batch)
        draws_done += batch
        for a, b in zip(pos_a, pos_b):
            if a == b or lin_id_list[a] == lin_id_list[b]:
                continue
            bucket = 'same_fate' if fate_list[a] == fate_list[b] else 'diff_fate'
            if len(buckets[bucket]) >= n_target_per_bucket:
                continue
            idx_a, idx_b = int(idx_arr[a]), int(idx_arr[b])
            key = (idx_a, idx_b) if idx_a < idx_b else (idx_b, idx_a)
            if key in seen[bucket]:
                continue
            seen[bucket].add(key)
            buckets[bucket].append((idx_a, idx_b))

    return buckets


def build_fate_canonical_pairs(idx_pairs: list[tuple[int, int]], frame: int,
                                age_by_idx: dict[int, int], lin_id_by_idx: dict[int, object],
                                ) -> list[tuple]:
    '''
    idx_pairs (from sample_cross_lineage_fate_pairs) -> the same 9-tuple
    shape shared.lineage_tree.canonical_index_pairs produces:
    (idx_a, idx_b, frame_a, frame_b, age_a, age_b, group_a, group_b,
    cluster_id) - so shared.pair_similarity.pair_distance_permutation_test/
    bootstrap_fold_change work completely unchanged.

    frame_a == frame_b == frame (both cells of a pair here are drawn from
    the SAME frame). group_a/group_b are always None: the null this
    feeds is frame-AND-age-matched only, deliberately NOT fate-matched -
    fate is exactly what this question tests, not a confound to control
    away (contrast notebooks/02_relatedness_by_degree.ipynb's own
    m_label-matched null, which exists for the opposite reason).

    cluster_id (bootstrap_fold_change's own tree-resampling key - see
    shared.pair_similarity._bootstrap_resampled_distances) is each pair's
    own unordered (lin_id_a, lin_id_b) combination, encoded as one
    string: a cross-lineage pair has no single shared lineage tree the
    way a relative pair does, so pairs that happen to repeat the SAME two
    lineages are at least kept together in one bootstrap draw, instead of
    being treated as fully independent observations.

    Inputs:
        idx_pairs:     [(idx_a, idx_b), ...] - already cross-lineage
        frame:         the frame these pairs were drawn from
        age_by_idx, lin_id_by_idx: {distance-matrix index: value}, for
            every cell in idx_pairs (e.g. shared.lineage_tree.build_age_by_cell /
            build_group_by_cell(..., 'lin_id'), re-keyed by distance-
            matrix index instead of (frame, pixel_id))
    Outputs:
        canonical_pairs: see shared.lineage_tree.canonical_index_pairs' own docstring
    '''
    canonical_pairs = []
    for idx_a, idx_b in idx_pairs:
        lin_a, lin_b = lin_id_by_idx[idx_a], lin_id_by_idx[idx_b]
        cluster_id = f'{min(lin_a, lin_b)}_{max(lin_a, lin_b)}'
        canonical_pairs.append((
            idx_a, idx_b, frame, frame, age_by_idx[idx_a], age_by_idx[idx_b], None, None, cluster_id,
        ))
    return canonical_pairs


def build_frame_fate_result(condition: str, modality: str, feature: str, frame: int, pair_type: str,
                             canonical_pairs: list, min_pairs_per_frame: int,
                             dist_matrix, pool_by_frame_and_age_dict: dict,
                             n_null_per_pair: int, test_seed: int, n_bootstrap: int, bootstrap_seed: int,
                             max_pairs: int, pair_sample_seed: int) -> dict:
    '''
    notebook 03's own counterpart to build_degree_result above: identical
    skip-check/subsample/test/bootstrap logic, reused directly - `frame`
    is passed through build_degree_result's own `degree` parameter,
    which that function only ever carries straight into its output dict
    and never uses for any decision (see its own docstring) - then
    re-tagged as 'frame', with 'pair_type' ('same_fate'/'diff_fate')
    added.

    canonical_pairs here are already capped at (at most) max_pairs BY
    CONSTRUCTION - sample_cross_lineage_fate_pairs draws directly up to
    n_target_per_bucket == max_pairs, rather than enumerating every true
    cross-lineage pair first and subsampling after - so
    build_degree_result's own subsample step never actually triggers
    here; max_pairs/pair_sample_seed are still passed through so this
    call stays otherwise identical to build_degree_result's.

    Inputs: see build_degree_result, plus frame/pair_type (tags carried
            into the output dict, same role condition/modality/feature/
            degree play there)
    Outputs: build_degree_result's own output dict, with 'degree' renamed
             to 'frame' and 'pair_type' added
    '''
    result = build_degree_result(
        condition, modality, feature, frame, canonical_pairs, min_pairs_per_frame,
        dist_matrix, pool_by_frame_and_age_dict, n_null_per_pair, test_seed, n_bootstrap, bootstrap_seed,
        max_pairs, pair_sample_seed,
    )
    result['frame'] = result.pop('degree')
    result['pair_type'] = pair_type
    return result
