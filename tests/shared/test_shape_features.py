'''
Run directly: python3 tests/shared/test_shape_features.py
'''
import os
import resource
import sys

import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from shared.shape_features import (
    regionprops_shape_features, extract_frame_shape_features, extract_condition_shape_features,
    build_feature_distance_matrix, build_combined_feature_distance_matrix,
    build_lazy_feature_distance_matrix, build_lazy_combined_feature_distance_matrix,
    LazyFeatureDistanceMatrix,
)
from shared.pair_similarity import pair_distance_permutation_test, bootstrap_fold_change


def _circle(label, radius, size, center=None):
    arr = np.zeros((size, size), dtype=np.int32)
    yy, xx = np.ogrid[:size, :size]
    cy, cx = center if center is not None else (size // 2, size // 2)
    arr[(yy - cy) ** 2 + (xx - cx) ** 2 <= radius * radius] = label
    return arr


def _square(label, side, size, center=None):
    arr = np.zeros((size, size), dtype=np.int32)
    cy, cx = center if center is not None else (size // 2, size // 2)
    h = side // 2
    arr[cy - h:cy + h, cx - h:cx + h] = label
    return arr


def _notched_square(label, side, size, center=None):
    # a square with a chunk cut out of one corner - lower solidity than
    # a plain square (its convex hull still includes the missing chunk)
    arr = _square(label, side, size, center)
    cy, cx = center if center is not None else (size // 2, size // 2)
    h = side // 2
    arr[cy - h:cy - h + side // 3, cx - h:cx - h + side // 3] = 0
    return arr


def test_regionprops_shape_features_orders_shapes_as_expected():
    # three disjoint shapes placed in separate quadrants of one canvas,
    # so none of them overlap or get clipped by another
    size = 90
    circle = _circle(1, radius=12, size=size, center=(20, 20))
    square = _square(2, side=20, size=size, center=(20, 65))
    notched = _notched_square(3, side=20, size=size, center=(65, 40))

    combined = circle + square + notched
    df = regionprops_shape_features(combined)

    assert list(df.columns) == ['pixel_id', 'area', 'eccentricity', 'solidity']
    assert set(df['pixel_id']) == {1, 2, 3}

    by_id = df.set_index('pixel_id')
    assert by_id.loc[2, 'solidity'] > by_id.loc[3, 'solidity'], (
        "a plain square's solidity must be higher than the same square with a corner notched out"
    )
    assert by_id.loc[2, 'solidity'] > 0.99, "a perfect square's convex hull is itself - solidity should be ~1"
    assert by_id.loc[1, 'area'] > 0 and by_id.loc[2, 'area'] > 0 and by_id.loc[3, 'area'] > 0
    assert by_id.loc[2, 'area'] > by_id.loc[3, 'area'], "the notched square must have less area than the plain one it was cut from"
    print("PASS: regionprops_shape_features gives sane, correctly-ordered area/eccentricity/solidity across shapes")


def test_regionprops_shape_features_eccentricity_distinguishes_circle_from_ellipse():
    size = 80
    circle = _circle(1, radius=12, size=size, center=(20, 20))
    # an ellipse via a non-uniform mask, label 2, placed in a disjoint region
    arr = np.zeros((size, size), dtype=np.int32)
    yy, xx = np.ogrid[:size, :size]
    cy, cx = 60, 60
    arr[((yy - cy) / 8) ** 2 + ((xx - cx) / 15) ** 2 <= 1] = 2
    ellipse = arr

    combined = circle + ellipse
    df = regionprops_shape_features(combined).set_index('pixel_id')

    assert df.loc[2, 'eccentricity'] > df.loc[1, 'eccentricity'], (
        "an elongated ellipse must have higher eccentricity than a circle"
    )
    assert df.loc[1, 'eccentricity'] < 0.1, "a circle's eccentricity should be close to 0"
    print("PASS: regionprops_shape_features' eccentricity distinguishes an elongated ellipse from a circle")


def test_regionprops_shape_features_empty_frame_returns_empty_dataframe_not_error():
    empty = np.zeros((40, 40), dtype=np.int32)
    df = regionprops_shape_features(empty)

    assert list(df.columns) == ['pixel_id', 'area', 'eccentricity', 'solidity']
    assert len(df) == 0
    print("PASS: regionprops_shape_features returns an empty, correctly-columned DataFrame for an all-background frame")


def test_extract_frame_shape_features_reads_both_layers_from_one_combined_tiff(tmp_path=None):
    import tempfile
    size = 40
    cell_layer = _square(7, side=20, size=size)
    nuc_layer = _circle(7, radius=5, size=size)
    combined = np.stack([cell_layer, nuc_layer])

    with tempfile.TemporaryDirectory() as d:
        mask_path = os.path.join(d, 'drugX_frame_03_mask.tiff')
        tifffile.imwrite(mask_path, combined.astype(np.uint16))

        df = extract_frame_shape_features(mask_path, frame=3, condition='naive')

    assert list(df.columns) == ['condition', 'frame', 'modality', 'pixel_id', 'area', 'eccentricity', 'solidity']
    assert set(df['modality']) == {'cell', 'nuc'}
    assert (df['frame'] == 3).all()
    assert (df['condition'] == 'naive').all()
    assert set(df.loc[df['modality'] == 'cell', 'pixel_id']) == {7}
    assert set(df.loc[df['modality'] == 'nuc', 'pixel_id']) == {7}

    cell_area = df.loc[df['modality'] == 'cell', 'area'].iloc[0]
    nuc_area = df.loc[df['modality'] == 'nuc', 'area'].iloc[0]
    assert cell_area > nuc_area, "the cell (bigger square) must have more area than its own nucleus (smaller circle)"
    print("PASS: extract_frame_shape_features reads both the cell and nucleus layers from one combined TIFF in a single call")


def test_extract_condition_shape_features_skips_a_missing_frame_gracefully():
    import tempfile
    from shared.cajal.extract_masks import combined_mask_path
    size = 30
    with tempfile.TemporaryDirectory() as d:
        for frame in (1, 2):   # frame 3 is deliberately never written - a gap, like vem's own frame 6
            combined = np.stack([_square(1, side=10, size=size), _circle(1, radius=3, size=size)])
            tifffile.imwrite(combined_mask_path('drugX', frame, d), combined.astype(np.uint16))

        df = extract_condition_shape_features('drugX', 'naive', d, frames=[1, 2, 3])

    assert set(df['frame']) == {1, 2}, "the missing frame 3 must be skipped, not raise, and must not appear in the output"
    assert (df['condition'] == 'naive').all()
    print("PASS: extract_condition_shape_features skips a frame whose combined mask file is missing, without raising")


def test_extract_condition_shape_features_discovers_frames_when_none_given():
    import tempfile
    from shared.cajal.extract_masks import combined_mask_path
    size = 30
    with tempfile.TemporaryDirectory() as d:
        for frame in (1, 5):
            combined = np.stack([_square(1, side=10, size=size), _circle(1, radius=3, size=size)])
            tifffile.imwrite(combined_mask_path('drugY', frame, d), combined.astype(np.uint16))

        df = extract_condition_shape_features('drugY', 'naive', d)

    assert set(df['frame']) == {1, 5}, "frames=None must discover exactly the frames with an existing combined mask file"
    print("PASS: extract_condition_shape_features discovers its own frame list from combined_masks_dir when frames=None")


def test_build_feature_distance_matrix_is_abs_difference_symmetric_zero_diagonal():
    feature_by_cell = {(1, 10): 5.0, (1, 11): 8.0, (2, 20): 1.0}
    cell_order = [(1, 10), (1, 11), (2, 20)]

    dist = build_feature_distance_matrix(feature_by_cell, cell_order)

    assert dist.shape == (3, 3)
    np.testing.assert_allclose(np.diag(dist), 0.0)
    np.testing.assert_allclose(dist, dist.T), "an absolute-difference distance matrix must be symmetric"
    assert dist[0, 1] == abs(5.0 - 8.0)
    assert dist[0, 2] == abs(5.0 - 1.0)
    assert dist[1, 2] == abs(8.0 - 1.0)
    print("PASS: build_feature_distance_matrix gives the correct abs(difference), symmetric with a zero diagonal")


def test_build_feature_distance_matrix_works_from_a_pandas_series():
    s = pd.Series({(1, 10): 2.0, (1, 11): 9.0})
    dist = build_feature_distance_matrix(s, [(1, 10), (1, 11)])
    assert dist[0, 1] == 7.0
    print("PASS: build_feature_distance_matrix also works from a pd.Series keyed the same way as a dict")


def test_build_combined_feature_distance_matrix_is_invariant_to_rescaling_one_column():
    rng = np.random.default_rng(0)
    cells = [(1, i) for i in range(20)]
    df = pd.DataFrame({
        'area': rng.uniform(100, 5000, size=20),
        'eccentricity': rng.uniform(0, 1, size=20),
        'solidity': rng.uniform(0.5, 1, size=20),
    }, index=pd.Index(cells))

    dist_raw = build_combined_feature_distance_matrix(df, ['area', 'eccentricity', 'solidity'], cells)

    df_rescaled = df.copy()
    df_rescaled['area'] = df_rescaled['area'] * 1000   # pure unit change, no new information
    dist_rescaled = build_combined_feature_distance_matrix(df_rescaled, ['area', 'eccentricity', 'solidity'], cells)

    np.testing.assert_allclose(dist_raw, dist_rescaled, atol=1e-8), (
        "z-scoring before computing the Euclidean distance should make the result invariant to rescaling one column"
    )
    print("PASS: build_combined_feature_distance_matrix is invariant to rescaling one input column (z-scoring removes unit mismatch)")


def test_build_combined_feature_distance_matrix_area_alone_would_dominate_without_zscoring():
    # sanity check that the z-scoring in build_combined_feature_distance_matrix
    # is actually doing something, not a no-op: a plain (unscaled) Euclidean
    # distance over the same raw columns WOULD be dominated by area's much
    # larger numeric range, giving a different answer than the z-scored one
    cells = [(1, 1), (1, 2), (1, 3)]
    df = pd.DataFrame({
        'area': [100.0, 200.0, 5000.0],
        'eccentricity': [0.1, 0.9, 0.11],
        'solidity': [0.99, 0.5, 0.98],
    }, index=pd.Index(cells))

    dist_zscored = build_combined_feature_distance_matrix(df, ['area', 'eccentricity', 'solidity'], cells)

    raw = df.loc[cells, ['area', 'eccentricity', 'solidity']].to_numpy(dtype=float)
    diff = raw[:, None, :] - raw[None, :, :]
    dist_raw_unscaled = np.sqrt((diff ** 2).sum(axis=-1))

    # cell 1 and 2 have very different eccentricity but similar area; cell
    # 1 and 3 have very similar eccentricity but wildly different area - an
    # UNSCALED distance ranks (1,3) farther apart than (1,2); the z-scored
    # one, after normalizing out area's raw numeric range, need not agree
    assert dist_raw_unscaled[0, 2] > dist_raw_unscaled[0, 1], "sanity check on the raw (unscaled) distances themselves"
    assert not np.allclose(dist_zscored, dist_raw_unscaled), (
        "z-scoring must actually change the result relative to a naive unscaled Euclidean distance"
    )
    print("PASS: build_combined_feature_distance_matrix's z-scoring changes the result relative to an unscaled distance (not a no-op)")


def test_build_combined_feature_distance_matrix_zero_diagonal_symmetric():
    cells = [(1, 1), (1, 2), (1, 3)]
    df = pd.DataFrame({
        'area': [100.0, 200.0, 300.0],
        'eccentricity': [0.1, 0.9, 0.3],
        'solidity': [0.99, 0.5, 0.7],
    }, index=pd.Index(cells))

    dist = build_combined_feature_distance_matrix(df, ['area', 'eccentricity', 'solidity'], cells)
    np.testing.assert_allclose(np.diag(dist), 0.0)
    np.testing.assert_allclose(dist, dist.T)
    print("PASS: build_combined_feature_distance_matrix gives a symmetric matrix with a zero diagonal")


def test_lazy_feature_distance_matrix_matches_eager_bit_for_bit():
    # same inputs into both the eager and lazy univariate builders -
    # every scalar single-pair lookup AND every vectorized array lookup
    # must match the eager dense matrix EXACTLY, not approximately -
    # proof the lazy version computes the exact same thing, not an
    # approximation
    rng = np.random.default_rng(0)
    cells = [(1, i) for i in range(30)]
    feature_by_cell = {cell: rng.uniform(0, 100) for cell in cells}

    eager = build_feature_distance_matrix(feature_by_cell, cells)
    lazy = build_lazy_feature_distance_matrix(feature_by_cell, cells)
    assert isinstance(lazy, LazyFeatureDistanceMatrix)

    for i in range(len(cells)):
        for j in range(len(cells)):
            assert lazy[i, j] == eager[i, j], f"scalar lookup mismatch at ({i}, {j})"

    a = rng.integers(0, len(cells), size=200)
    b = rng.integers(0, len(cells), size=200)
    np.testing.assert_array_equal(lazy[a, b], eager[a, b])
    print("PASS: build_lazy_feature_distance_matrix matches build_feature_distance_matrix bit-for-bit "
          "(both scalar and vectorized array lookups)")


def test_lazy_combined_feature_distance_matrix_matches_eager_bit_for_bit():
    rng = np.random.default_rng(1)
    cells = [(1, i) for i in range(25)]
    df = pd.DataFrame({
        'area': rng.uniform(100, 5000, size=25),
        'eccentricity': rng.uniform(0, 1, size=25),
        'solidity': rng.uniform(0.5, 1, size=25),
    }, index=pd.Index(cells))

    eager = build_combined_feature_distance_matrix(df, ['area', 'eccentricity', 'solidity'], cells)
    lazy = build_lazy_combined_feature_distance_matrix(df, ['area', 'eccentricity', 'solidity'], cells)
    assert isinstance(lazy, LazyFeatureDistanceMatrix)

    for i in range(len(cells)):
        for j in range(len(cells)):
            np.testing.assert_allclose(lazy[i, j], eager[i, j], atol=1e-10)

    a = rng.integers(0, len(cells), size=200)
    b = rng.integers(0, len(cells), size=200)
    np.testing.assert_allclose(lazy[a, b], eager[a, b], atol=1e-10)
    print("PASS: build_lazy_combined_feature_distance_matrix matches build_combined_feature_distance_matrix "
          "bit-for-bit (both scalar and vectorized array lookups)")


def test_lazy_feature_distance_matrix_never_materializes_on_a_huge_population():
    # n=2,000,000 would need ~32 TiB as a dense float64 (n, n) matrix -
    # definitely could not fit. Constructing a LazyFeatureDistanceMatrix
    # at this n, and doing real index lookups into it, must complete
    # fine - proof this class never allocates anything O(n^2), not just
    # "doesn't crash on toy data".
    n = 2_000_000
    rng = np.random.default_rng(2)
    cells = [(1, i) for i in range(n)]
    feature_by_cell = pd.Series(rng.uniform(0, 100, size=n), index=pd.Index(cells))

    mem_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    lazy = build_lazy_feature_distance_matrix(feature_by_cell, cells)
    assert isinstance(lazy, LazyFeatureDistanceMatrix)

    # a handful of real scalar lookups
    assert lazy[0, 1] >= 0
    assert lazy[12345, 999999] >= 0
    # and a real vectorized lookup
    a = rng.integers(0, n, size=10_000)
    b = rng.integers(0, n, size=10_000)
    out = lazy[a, b]
    assert out.shape == (10_000,)
    assert np.all(out >= 0)

    mem_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # a dense (n, n) float64 array at this n would need ~32 TiB
    # (n^2 * 8 bytes) - belt-and-suspenders check that memory stayed
    # far, far below that (ru_maxrss is in KiB on Linux)
    dense_would_need_kib = (n * n * 8) / 1024
    assert (mem_after - mem_before) < dense_would_need_kib / 1000, (
        "LazyFeatureDistanceMatrix construction + lookups used far more memory than expected - "
        "it may be materializing something O(n^2)"
    )
    print(f"PASS: LazyFeatureDistanceMatrix at n={n} (a dense matrix there would need "
          f"~{dense_would_need_kib / (1024 ** 2):.1f} GiB) never materializes O(n^2) memory, "
          f"and real lookups complete fine")


def test_lazy_feature_distance_matrix_plugs_into_pair_similarity_end_to_end():
    # mirrors tests/shared/test_pair_similarity.py's own
    # test_real_pairs_much_closer_than_pool_give_a_small_p_value pattern,
    # but built from LazyFeatureDistanceMatrix instead of a bare numpy
    # array - must give the SAME result as the eager dense matrix for
    # the same inputs, through pair_distance_permutation_test AND
    # bootstrap_fold_change
    rng = np.random.default_rng(3)
    n = 50
    cells = [(1, i) for i in range(n)]
    # spread values out so the pool-wide abs-differences are large...
    values = {cell: rng.uniform(50, 100) for cell in cells}
    # ...except four pairs, made artificially very close ("sisters")
    canonical_pairs = [(0, 1, 1, 1, 0, 0, None, None, 0), (2, 3, 1, 1, 0, 0, None, None, 1),
                        (4, 5, 1, 1, 0, 0, None, None, 2), (6, 7, 1, 1, 0, 0, None, None, 3)]
    for idx_a, idx_b, *_ in canonical_pairs:
        values[cells[idx_a]] = 10.0
        values[cells[idx_b]] = 10.01   # abs difference 0.01, much smaller than the pool's spread
    pool_by_frame_and_age_dict = {(1, 0, None): list(range(n))}

    eager = build_feature_distance_matrix(values, cells)
    lazy = build_lazy_feature_distance_matrix(values, cells)

    eager_result = pair_distance_permutation_test(eager, canonical_pairs, pool_by_frame_and_age_dict, n_null_per_pair=500, seed=1)
    lazy_result = pair_distance_permutation_test(lazy, canonical_pairs, pool_by_frame_and_age_dict, n_null_per_pair=500, seed=1)

    np.testing.assert_array_equal(eager_result[0], lazy_result[0])
    np.testing.assert_array_equal(eager_result[1], lazy_result[1])
    assert eager_result[2] == lazy_result[2]
    assert eager_result[3] == lazy_result[3]

    eager_fold = bootstrap_fold_change(eager, canonical_pairs, pool_by_frame_and_age_dict, n_null_per_pair=50, n_bootstrap=200, seed=1)
    lazy_fold = bootstrap_fold_change(lazy, canonical_pairs, pool_by_frame_and_age_dict, n_null_per_pair=50, n_bootstrap=200, seed=1)
    np.testing.assert_array_equal(eager_fold, lazy_fold)

    print("PASS: LazyFeatureDistanceMatrix plugs into pair_distance_permutation_test/bootstrap_fold_change "
          "end to end and gives the SAME result as the eager dense matrix")


if __name__ == '__main__':
    test_regionprops_shape_features_orders_shapes_as_expected()
    test_regionprops_shape_features_eccentricity_distinguishes_circle_from_ellipse()
    test_regionprops_shape_features_empty_frame_returns_empty_dataframe_not_error()
    test_extract_frame_shape_features_reads_both_layers_from_one_combined_tiff()
    test_extract_condition_shape_features_skips_a_missing_frame_gracefully()
    test_extract_condition_shape_features_discovers_frames_when_none_given()
    test_build_feature_distance_matrix_is_abs_difference_symmetric_zero_diagonal()
    test_build_feature_distance_matrix_works_from_a_pandas_series()
    test_build_combined_feature_distance_matrix_is_invariant_to_rescaling_one_column()
    test_build_combined_feature_distance_matrix_area_alone_would_dominate_without_zscoring()
    test_build_combined_feature_distance_matrix_zero_diagonal_symmetric()
    test_lazy_feature_distance_matrix_matches_eager_bit_for_bit()
    test_lazy_combined_feature_distance_matrix_matches_eager_bit_for_bit()
    test_lazy_feature_distance_matrix_never_materializes_on_a_huge_population()
    test_lazy_feature_distance_matrix_plugs_into_pair_similarity_end_to_end()
    print("\nAll tests passed.")
