import glob
import os
import re

import numpy as np
import pandas as pd
import tifffile
from skimage.measure import regionprops_table

from shared.cajal.extract_masks import combined_mask_path

###### Basic scalar shape descriptors (Area, Eccentricity, Solidity),
#  computed directly from this repo's labeled combined-mask TIFFs via
#  skimage.measure.regionprops_table - an alternative representation to
#  CAJAL's Gromov-Wasserstein distance matrix (shared/cajal/), much
#  cheaper since regionprops_table works on a whole labeled 2D array in
#  one call and never needs each cell cropped/padded out individually
#  the way shared/cajal/extract_masks.py does for CAJAL. The functions
#  below that build a distance matrix out of one or several of these
#  features exist so every EXISTING distance-matrix consumer
#  (shared/pair_similarity.py, shared/morphology_predicts_fate.py) can
#  be reused completely unchanged - they only ever index a plain (n, n)
#  array by [idx_a, idx_b] and were never actually specific to CAJAL.

_FEATURE_COLUMNS = ['pixel_id', 'area', 'eccentricity', 'solidity']
_FRAME_FEATURE_COLUMNS = ['condition', 'frame', 'modality'] + _FEATURE_COLUMNS


def regionprops_shape_features(label_image: np.ndarray) -> pd.DataFrame:
    '''
    Basic scalar shape descriptors for every labeled region in a single
    2D labeled array, via skimage.measure.regionprops_table - vectorized
    across every label in one call, rather than looping per label with
    regionprops() (which this repo might otherwise be tempted to do,
    following shared/cajal/extract_masks.py's own per-cell crop/pad
    pattern for CAJAL - unnecessary here, since regionprops_table
    computes every label's own properties straight off the whole array).

    An all-background label_image (e.g. a frame with zero sampled
    cells, or a frame missing entirely - see
    extract_condition_shape_features) needs no special-case handling:
    regionprops_table itself already returns correctly-shaped, empty
    arrays for every requested property when there are no non-zero
    labels at all, rather than raising - confirmed directly, not just
    assumed. This function still asserts on `label_image` to make sure
    the CALLER is passing a single labeled layer, not e.g. the raw
    2-layer combined mask array by mistake.

    Inputs:
        label_image: (H, W) int array, 0 = background, each connected
                      region's own pixel_id baked in as its label VALUE
                      (shared/cajal/extract_masks.py's combined mask
                      format for one layer - NOT a distance-matrix index)
    Outputs:
        df: columns [pixel_id, area, eccentricity, solidity] - one row
            per distinct non-zero label, zero rows (same columns) if
            label_image is all background
    '''
    assert label_image.ndim == 2, f"expected a single 2D labeled layer, got shape {label_image.shape}"

    props = regionprops_table(label_image, properties=['label', 'area', 'eccentricity', 'solidity'])
    df = pd.DataFrame(props)
    df = df.rename(columns={'label': 'pixel_id'})
    df['pixel_id'] = df['pixel_id'].astype(np.int64)
    return df[_FEATURE_COLUMNS]


def extract_frame_shape_features(mask_path: str, frame: int, condition: str) -> pd.DataFrame:
    '''
    One frame's basic shape features for BOTH the cell and nucleus
    layers, read directly off the combined 2-layer mask TIFF (layer 0 =
    cell, layer 1 = nucleus - shared/cajal/extract_masks.py's format)
    in a single tifffile.imread call, rather than requiring the caller
    to first split the two layers into separate single-layer TIFFs the
    way extract_masks.py's own extract_frame_masks does for CAJAL - that
    split exists there only because CAJAL needs each cell cropped/padded
    out individually; regionprops_table works directly on the whole
    labeled array for either layer as-is, so there is nothing to gain by
    splitting first.

    'cell' and 'nuc' are kept as two parallel rows tagged by a
    `modality` column rather than merged into one row per pixel_id - the
    same separate-but-parallel treatment shared/cajal/run_cajal.py and
    extract_masks.py already give the two (own CAJAL run each, own
    output directory each): a pixel_id's cell-layer region and its
    nucleus-layer region are two different shapes (a nucleus is never
    the same outline as its cell), so flattening them into one row
    would require picking column-name suffixes for every feature
    instead of just filtering on `modality`.

    Inputs:
        mask_path: path to a combined {drug}_frame_XX_mask.tiff (e.g.
                   from shared.cajal.extract_masks.combined_mask_path)
        frame:     the frame number this mask is from - stamped onto
                   every output row, not read from mask_path itself
        condition: this analysis's own label for the drug/condition
                   this frame belongs to (e.g. 'naive', 'before-drug' -
                   see extract_condition_shape_features for why this
                   can differ from the `drug` a mask file is named
                   after) - stamped onto every output row, the same
                   role as select_cells.py's own 'condition' column
    Outputs:
        df: columns [condition, frame, modality, pixel_id, area,
            eccentricity, solidity] - one row per labeled region across
            BOTH layers ('cell'/'nuc' in `modality`); a layer with no
            labeled regions at all just contributes zero rows for it
    '''
    combined = tifffile.imread(mask_path)
    assert combined.ndim == 3 and combined.shape[0] == 2, (
        f"{mask_path}: expected a combined 2-layer (cell, nuc) mask TIFF, got shape {combined.shape}"
    )

    parts = []
    for modality, layer in (('cell', combined[0]), ('nuc', combined[1])):
        layer_df = regionprops_shape_features(layer)
        layer_df.insert(0, 'modality', modality)
        parts.append(layer_df)

    df = pd.concat(parts, ignore_index=True)
    df.insert(0, 'frame', frame)
    df.insert(0, 'condition', condition)
    return df[_FRAME_FEATURE_COLUMNS]


def extract_condition_shape_features(drug: str, condition: str, combined_masks_dir: str,
                                      frames: list[int] | None = None) -> pd.DataFrame:
    '''
    Every frame's shape features for one condition, concatenated - the
    across-frames counterpart to extract_frame_shape_features.

    `frames=None` (the default) discovers which frames exist by listing
    combined_masks_dir for files matching f'{drug}_frame_*_mask.tiff'
    (the same naming shared.cajal.extract_masks.combined_mask_path
    writes/reads) rather than requiring the caller to already know the
    condition's own frame range. Pass an explicit list instead to
    restrict to a known window (e.g. one analysis's own
    min_frame/max_frame, like analyses/04's CONDITIONS).

    Either way, a frame in that list (explicit or discovered) whose
    combined mask file turns out to be missing is skipped with a
    printed warning, not an error - the same "a frame can have a gap,
    don't assume every configured frame has data" tolerance this repo
    already relies on elsewhere for exactly this dataset (e.g.
    vem_1uM_144hrsbefore's frame 6, missing entirely as of writing - see
    analyses/04_vem_144hr_lineage_relatedness/config.py and its own
    select_cells.py, which skips a frame with zero has_mask=True cells
    the same way).

    Inputs:
        drug:               the drug/file-naming key combined mask
                            filenames were written under (e.g. config.py's
                            DRUG) - not necessarily the same as
                            `condition` below: analyses/04's CONDITIONS
                            has 'before-drug' and 'after-drug' as two
                            different conditions that both read masks
                            named after the SAME drug
        condition:          this analysis's own label stamped onto every
                            output row (see extract_frame_shape_features)
        combined_masks_dir: directory holding combined
                            {drug}_frame_XX_mask.tiff files (e.g.
                            config.py's COMBINED_MASKS_DIR)
        frames:             explicit frame numbers to use, or None to
                            discover every frame with a matching file in
                            combined_masks_dir
    Outputs:
        df: every frame's rows concatenated (see
            extract_frame_shape_features for columns), or an empty
            DataFrame with those same columns if not a single requested
            frame had a mask file to read
    '''
    if frames is None:
        pattern = os.path.join(combined_masks_dir, f'{drug}_frame_*_mask.tiff')
        found = glob.glob(pattern)
        frames = sorted(int(re.search(r'_frame_(\d+)_mask\.tiff$', path).group(1)) for path in found)
        assert frames, f"no combined mask files found matching {pattern} - nothing to extract"

    parts = []
    for frame in frames:
        mask_path = combined_mask_path(drug, frame, combined_masks_dir)
        if not os.path.exists(mask_path):
            print(f"    {condition} frame {frame}: no combined mask file at {mask_path} - skipping")
            continue
        parts.append(extract_frame_shape_features(mask_path, frame, condition))

    if not parts:
        return pd.DataFrame(columns=_FRAME_FEATURE_COLUMNS)
    return pd.concat(parts, ignore_index=True)


def _zscore_feature_values(values: np.ndarray, feature_columns: list[str]) -> np.ndarray:
    '''
    z-score each column of a 2D (n, k) array of raw feature values -
    mean-subtracted, std-divided, computed across exactly the n rows
    given (never some external reference population). Factored out of
    build_combined_feature_distance_matrix so its lazy counterpart
    (build_lazy_combined_feature_distance_matrix) applies EXACTLY the
    same scaling rather than maintaining its own separately-drifting
    copy of the same few lines.

    Inputs:
        values:          (n, k) raw feature values, one row per cell,
                         one column per feature
        feature_columns: the k feature names `values`' columns came
                         from, in order - used only to name the
                         offending column(s) in the zero-variance
                         assertion below
    Outputs:
        z: (n, k) z-scored values
    '''
    std = values.std(axis=0)
    assert np.all(std > 0), (
        f"at least one of {feature_columns} has zero variance across these {len(values)} cells - "
        f"z-scoring it would divide by zero"
    )
    return (values - values.mean(axis=0)) / std


class LazyFeatureDistanceMatrix:
    '''
    A drop-in, on-demand replacement for build_feature_distance_matrix's/
    build_combined_feature_distance_matrix's own eager (n, n) numpy
    array - built from the SAME per-cell feature values (one scalar
    feature's values, for the univariate abs-difference case, or several
    features' z-scored values, for the combined-Euclidean case), but
    NEVER materializes anything of size O(n^2): __getitem__ computes
    only the specific entries asked for, each time they're asked for.

    Exists because shared/pair_similarity.py's own distance-matrix
    consumers (pair_distance_permutation_test, bootstrap_fold_change,
    bootstrap_cluster_effect_size, and the shared _draw_matched_null/
    _bootstrap_resampled_distances helpers behind them) only ever touch
    their dist_matrix argument via two indexing patterns - a scalar
    lookup `dist_matrix[idx_a, idx_b]` (once per canonical pair) and a
    vectorized fancy-index lookup `dist_matrix[a, b]` with a/b equal-
    length numpy int arrays (for the null draws) - never `.shape`,
    `.copy()`, or anything else ndarray-specific. Implementing just
    those two `__getitem__` shapes is therefore a fully compatible
    substitute for a dense array there, with no changes needed to
    shared/pair_similarity.py itself.

    This matters once a population is too large for build_feature_
    distance_matrix's own dense (n, n) float64 array to fit in memory at
    all (e.g. a full, unsampled timecourse - see
    analyses/06_basic_shape_features/config.py's own comment on why that
    analysis affords skipping CAJAL's sampling budget, and
    notebooks/02_relatedness_by_degree.ipynb, which hit exactly this:
    a real run's 437,338 cells would need a 1.39 TiB dense matrix).
    regionprops feature EXTRACTION is linear in cell count (cheap), but
    a MATERIALIZED all-pairs distance matrix built from those features
    is still quadratic in memory regardless of how cheap each entry is
    to compute - this class keeps the cheap part cheap without ever
    paying the quadratic memory cost, by computing each requested entry
    independently instead of the full n x n cross product.
    '''

    def __init__(self, values: np.ndarray):
        '''
        Inputs:
            values: (n,) raw scalar feature values in `cell_order`'s own
                    order (univariate abs-difference case), or (n, k)
                    z-scored feature values in the same row order
                    (combined-Euclidean case) - see
                    build_lazy_feature_distance_matrix/
                    build_lazy_combined_feature_distance_matrix, which
                    build this array the same way their eager
                    counterparts do, and are the intended way to
                    construct this class
        '''
        self._values = values

    def __getitem__(self, key):
        '''
        key = (a, b), each either a plain Python int (returns a scalar)
        or a numpy int array (returns an array of the same shape,
        element-wise over (a[i], b[i]) pairs) - matching exactly how a
        dense (n, n) numpy array would be indexed by
        shared/pair_similarity.py's own two call shapes, but evaluated
        only for the specific pairs given, never the full n x n
        cross product.
        '''
        a, b = key
        if self._values.ndim == 1:
            return np.abs(self._values[a] - self._values[b])
        diff = self._values[a] - self._values[b]
        return np.sqrt((diff ** 2).sum(axis=-1))


def build_feature_distance_matrix(feature_by_cell: dict[tuple[int, int], float] | pd.Series,
                                   cell_order: list[tuple[int, int]]) -> np.ndarray:
    '''
    (n, n) matrix where matrix[i, j] = abs(feature_by_cell[cell_order[i]]
    - feature_by_cell[cell_order[j]]) - treating a single scalar shape
    feature's own absolute difference AS a "distance", so every existing
    distance-matrix consumer (shared/pair_similarity.py's
    pair_distance_permutation_test/bootstrap_fold_change/
    bootstrap_cluster_effect_size, shared/morphology_predicts_fate.py's
    knn_prediction_permutation_test) works completely unchanged on ONE
    basic feature at a time, treated on its own - none of them do
    anything beyond [idx_a, idx_b] lookups into a plain (n, n) array, so
    none of them were ever actually specific to CAJAL's GW distance.

    Vectorized via numpy broadcasting rather than a double Python loop -
    this needs to stay cheap for n up into the thousands (this repo's
    usual per-condition sample size). For a population too large for a
    dense (n, n) array to fit in memory at all, see
    build_lazy_feature_distance_matrix below instead - same inputs, same
    [idx_a, idx_b]/[a, b] indexing contract, but never materializes the
    full matrix.

    Inputs:
        feature_by_cell: {(frame, pixel_id): value}, or a pd.Series
                         indexed the same way - one scalar feature value
                         per cell (e.g. an 'area'/'eccentricity'/
                         'solidity' column from
                         extract_condition_shape_features, restricted to
                         one modality and keyed by (frame, pixel_id))
        cell_order:      [(frame, pixel_id), ...] - the row/col order of
                         the distance matrix to build; every entry must
                         be a key in feature_by_cell
    Outputs:
        dist_matrix: (len(cell_order), len(cell_order)), symmetric, zero
                     diagonal
    '''
    values = np.array([feature_by_cell[cell] for cell in cell_order], dtype=float)
    return np.abs(values[:, None] - values[None, :])


def build_lazy_feature_distance_matrix(feature_by_cell: dict[tuple[int, int], float] | pd.Series,
                                        cell_order: list[tuple[int, int]]) -> 'LazyFeatureDistanceMatrix':
    '''
    LazyFeatureDistanceMatrix counterpart to build_feature_distance_matrix
    above - same inputs, same per-cell values, same abs-difference
    "distance", but never allocates an (n, n) array: entries are
    computed on demand by the returned object's own __getitem__.

    Use this instead of build_feature_distance_matrix whenever n is too
    large for a dense float64 (n, n) array to fit in memory (e.g.
    analyses/06_basic_shape_features's full-timecourse naive/vem_1uM
    runs - see notebooks/02_relatedness_by_degree.ipynb) - every
    existing distance-matrix consumer in shared/pair_similarity.py works
    unchanged either way, since none of them do anything beyond the
    [idx_a, idx_b]/[a, b] indexing both this and the eager builder
    support identically.

    Inputs:
        feature_by_cell: see build_feature_distance_matrix
        cell_order:      see build_feature_distance_matrix
    Outputs:
        dist_matrix: a LazyFeatureDistanceMatrix of "shape"
                     (len(cell_order), len(cell_order)), symmetric, zero
                     diagonal - but never materialized as such
    '''
    values = np.array([feature_by_cell[cell] for cell in cell_order], dtype=float)
    return LazyFeatureDistanceMatrix(values)


def build_combined_feature_distance_matrix(feature_df: pd.DataFrame, feature_columns: list[str],
                                            cell_order: list[tuple[int, int]]) -> np.ndarray:
    '''
    (n, n) Euclidean distance matrix across SEVERAL features at once,
    each z-scored (mean-subtracted, std-divided, computed across exactly
    the cells in `cell_order` - never some external reference
    population) BEFORE the distance is computed - for a "do these
    features JOINTLY predict fate" test
    (shared.morphology_predicts_fate), as distinct from
    build_feature_distance_matrix's own univariate per-feature distance.

    z-scoring first matters purely because of a UNIT mismatch, not any
    claim about which feature is biologically more informative: area is
    in raw pixel^2 units with a numeric range that can run into the
    thousands, while eccentricity/solidity are both already bounded in
    [0, 1]. Without rescaling, a plain Euclidean distance over the raw
    columns would be driven almost entirely by area alone, regardless of
    whether eccentricity or solidity actually carry more of the real
    fate-predictive signal.

    Still the right choice for a small-to-moderate population that needs
    a real, materialized all-pairs matrix (e.g. for
    shared.morphology_predicts_fate.nearest_neighbor_indices's true
    all-pairs k-NN, as notebooks/01_morphology_predicts_fate.ipynb -
    frame-1 only, a much smaller population - uses it for). For a
    population too large to materialize densely, see
    build_lazy_combined_feature_distance_matrix below instead.

    Inputs:
        feature_df:      a DataFrame indexed by (frame, pixel_id) - e.g.
                         extract_condition_shape_features(...) restricted
                         to one modality (a given (frame, pixel_id) can
                         appear twice, once per 'cell'/'nuc' row - pick
                         one modality, or fold modality into the index
                         too, before calling this) and then
                         .set_index(['frame', 'pixel_id']) - must cover
                         every cell in cell_order
        feature_columns: which columns of feature_df to combine, e.g.
                         ['area', 'eccentricity', 'solidity']
        cell_order:      [(frame, pixel_id), ...] - the row/col order of
                         the distance matrix to build
    Outputs:
        dist_matrix: (len(cell_order), len(cell_order)), symmetric, zero
                     diagonal
    '''
    values = feature_df.loc[cell_order, feature_columns].to_numpy(dtype=float)
    z = _zscore_feature_values(values, feature_columns)

    diff = z[:, None, :] - z[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=-1))


def build_lazy_combined_feature_distance_matrix(feature_df: pd.DataFrame, feature_columns: list[str],
                                                 cell_order: list[tuple[int, int]]) -> 'LazyFeatureDistanceMatrix':
    '''
    LazyFeatureDistanceMatrix counterpart to
    build_combined_feature_distance_matrix above - same inputs, same
    z-scoring (via the exact same _zscore_feature_values helper, so the
    two builders can never silently drift apart from each other), same
    z-scored Euclidean "distance", but never allocates an (n, n) array:
    entries are computed on demand by the returned object's own
    __getitem__.

    Inputs:
        feature_df:      see build_combined_feature_distance_matrix
        feature_columns: see build_combined_feature_distance_matrix
        cell_order:      see build_combined_feature_distance_matrix
    Outputs:
        dist_matrix: a LazyFeatureDistanceMatrix of "shape"
                     (len(cell_order), len(cell_order)), symmetric, zero
                     diagonal - but never materialized as such
    '''
    values = feature_df.loc[cell_order, feature_columns].to_numpy(dtype=float)
    z = _zscore_feature_values(values, feature_columns)
    return LazyFeatureDistanceMatrix(z)
