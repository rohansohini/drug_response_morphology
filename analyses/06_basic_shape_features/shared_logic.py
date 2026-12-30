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
