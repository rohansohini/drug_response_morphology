'''
Run directly: python3 tests/shared/test_representative_shapes.py
'''
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from shared.representative_shapes import (
    assign_kmeans_regions, crop_cell_shape, pick_representative_shapes,
    build_label_to_index, pick_region_medoid, plot_embedding_by_region, plot_representative_shapes, REGION_COLORS,
)


def test_assign_kmeans_regions_separates_well_separated_clusters():
    rng = np.random.default_rng(0)
    n = 30
    pts = np.vstack([
        rng.normal([0, 0], 0.2, (n, 2)),
        rng.normal([20, 20], 0.2, (n, 2)),
        rng.normal([0, 20], 0.2, (n, 2)),
    ])
    df = pd.DataFrame({'dim_0': pts[:, 0], 'dim_1': pts[:, 1]})

    result = assign_kmeans_regions(df, n_regions=3)

    assert set(result['region'].unique()) == {0, 1, 2}
    # each of the 3 true groups must land entirely in its own region
    for start in [0, n, 2 * n]:
        group_regions = result['region'].iloc[start:start + n]
        assert group_regions.nunique() == 1, f"expected one region per well-separated cluster, got {group_regions.unique()}"

    print("PASS: assign_kmeans_regions puts each well-separated cluster into its own region")


def _write_mask_with_two_cells(path, shape=(400, 400)):
    mask = np.zeros(shape, dtype=np.uint16)
    mask[100:110, 100:110] = 1   # cell 1, near (105, 105)
    mask[300:320, 300:320] = 2   # cell 2, near (310, 310) - bigger, near the corner
    tifffile.imwrite(path, mask)
    return mask


def test_crop_cell_shape_isolates_only_the_requested_cell():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'mask.tiff')
        _write_mask_with_two_cells(path)

        crop = crop_cell_shape(path, pixel_id=1, half_width=50)

        assert crop.shape == (100, 100), f"expected a fixed (100, 100) crop, got {crop.shape}"
        assert set(np.unique(crop)) == {0, 1}, "expected only background (0) and cell 1's own id in the crop"
        assert (crop == 1).sum() == 100, "expected all 100 of cell 1's pixels to appear in the crop"

        print("PASS: crop_cell_shape isolates only the requested cell's own pixels")


def test_crop_cell_shape_same_size_even_near_image_edge():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'mask.tiff')
        mask = np.zeros((200, 200), dtype=np.uint16)
        mask[0:10, 0:10] = 5   # cell right at the top-left corner
        tifffile.imwrite(path, mask)

        crop = crop_cell_shape(path, pixel_id=5, half_width=50)

        assert crop.shape == (100, 100), f"expected the same fixed (100, 100) crop even at the image edge, got {crop.shape}"
        assert (crop == 5).sum() == 100, "expected all of the edge cell's pixels to still appear, just shifted within the crop"

        print("PASS: crop_cell_shape keeps a consistent output size even when the cell sits at the image edge")


def test_crop_cell_shape_warns_when_half_width_too_small():
    import io
    import contextlib

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'mask.tiff')
        mask = np.zeros((400, 400), dtype=np.uint16)
        mask[100:200, 100:200] = 1   # a 100x100 cell
        tifffile.imwrite(path, mask)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            crop_cell_shape(path, pixel_id=1, half_width=10)   # way too small for a 100x100 cell
        assert 'WARNING' in buf.getvalue() and 'too small' in buf.getvalue()

        print("PASS: crop_cell_shape warns when half_width can't fully contain the cell")


def test_build_label_to_index_keys_by_condition_frame_and_pixel_id():
    # two conditions share the same (frame, pixel_id) - must stay distinct
    labels = ['naive_frame_01_pixel_5', 'vem_1uM_frame_01_pixel_5', 'naive_frame_12_pixel_7']
    label_to_index = build_label_to_index(labels)
    assert label_to_index == {('naive', 1, 5): 0, ('vem_1uM', 1, 5): 1, ('naive', 12, 7): 2}

    try:
        build_label_to_index(['naive_frame_01_pixel_5', 'naive_frame_1_pixel_5'])
    except AssertionError:
        pass
    else:
        raise AssertionError("expected a duplicate (condition, frame, pixel_id) label to raise")

    print("PASS: build_label_to_index keys by (condition, frame, pixel_id) and rejects duplicates")


def test_pick_region_medoid_uses_real_distance_not_2d_centroid():
    # 4 cells: in 2D, pixel_id 10 sits exactly at the region's average
    # position (the old centroid rule would pick it), but in REAL distance
    # it is far from everyone - pixel_id 11 has the lowest mean real
    # distance to the rest (1+1+5 vs 10's 5+5+5) and must win
    dist_matrix = np.array([
        [0, 5, 5, 5],
        [5, 0, 1, 1],
        [5, 1, 0, 2],
        [5, 1, 2, 0],
    ], dtype=float)
    label_to_index = {('naive', 1, 10): 0, ('naive', 1, 11): 1, ('naive', 1, 12): 2, ('naive', 1, 13): 3}
    region_df = pd.DataFrame({
        'condition': ['naive'] * 4, 'frame': [1] * 4, 'pixel_id': [10, 11, 12, 13],
        'dim_0': [0.0, 5.0, -5.0, 0.0], 'dim_1': [0.0, 0.0, 0.0, 6.0],
    })

    medoid = pick_region_medoid(region_df, dist_matrix, label_to_index)
    assert medoid['pixel_id'] == 11, f"expected pixel_id 11 (lowest mean real distance), got {medoid['pixel_id']}"

    # same answer regardless of chunking
    medoid_chunked = pick_region_medoid(region_df, dist_matrix, label_to_index, chunk_size=1)
    assert medoid_chunked['pixel_id'] == 11

    print("PASS: pick_region_medoid picks the lowest-mean-real-distance cell, not the 2D-centroid cell")


def test_pick_region_medoid_distinguishes_conditions_with_same_frame_and_pixel_id():
    # ('vem', 1, 11) is the true medoid; ('naive', 1, 11) shares its
    # (frame, pixel_id) but is a different cell far from everyone
    dist_matrix = np.array([
        [0, 9, 9, 9],
        [9, 0, 1, 1],
        [9, 1, 0, 3],
        [9, 1, 3, 0],
    ], dtype=float)
    label_to_index = {('naive', 1, 11): 0, ('vem', 1, 11): 1, ('vem', 1, 12): 2, ('vem', 1, 13): 3}
    region_df = pd.DataFrame({
        'condition': ['naive', 'vem', 'vem', 'vem'], 'frame': [1] * 4, 'pixel_id': [11, 11, 12, 13],
    })

    medoid = pick_region_medoid(region_df, dist_matrix, label_to_index)
    assert (medoid['condition'], medoid['pixel_id']) == ('vem', 11)

    print("PASS: pick_region_medoid resolves cells by condition too, not just (frame, pixel_id)")


def test_pick_region_medoid_raises_when_a_cell_is_missing_from_the_matrix():
    dist_matrix = np.array([[0, 1], [1, 0]], dtype=float)
    label_to_index = {('naive', 1, 10): 0, ('naive', 1, 11): 1}
    region_df = pd.DataFrame({'condition': ['naive'] * 3, 'frame': [1] * 3, 'pixel_id': [10, 11, 999]})

    try:
        pick_region_medoid(region_df, dist_matrix, label_to_index)
    except AssertionError as e:
        assert "don't match" in str(e)
    else:
        raise AssertionError("expected a cell missing from the distance matrix to raise")

    print("PASS: pick_region_medoid raises when the embedding and distance matrix don't match")


def test_pick_representative_shapes_picks_each_regions_real_distance_medoid():
    with tempfile.TemporaryDirectory() as tmp:
        masks_dir = os.path.join(tmp, 'masks')
        os.makedirs(os.path.join(masks_dir, 'cell'))
        mask = np.zeros((400, 400), dtype=np.uint16)
        for pid in range(1, 7):
            r = 30 + 60 * (pid - 1)
            mask[r:r + 10, r:r + 10] = pid
        tifffile.imwrite(os.path.join(masks_dir, 'cell', 'naive_frame_01_cell_mask_sampled.tiff'), mask)

        # two well-separated 2D regions: pixel_ids 1-3 near (0,0), 4-6
        # near (10,10). In each region the cell nearest the 2D centroid
        # (pixel_id 1 and 4, sitting exactly on it) is NOT the real-
        # distance medoid - pixel_id 2 and 6 are.
        df = pd.DataFrame({
            'dim_0':     [0.0, 1.0, -1.0, 10.0, 11.0, 9.0],
            'dim_1':     [0.0, 1.0, -1.0, 10.0, 11.0, 9.0],
            'condition': ['naive'] * 6,
            'frame':     [1] * 6,
            'pixel_id':  [1, 2, 3, 4, 5, 6],
        })
        dist_matrix = np.full((6, 6), 20.0)
        np.fill_diagonal(dist_matrix, 0.0)
        # region A (rows 0-2): 1 is far from 2 and 3; 2-3 close
        dist_matrix[0, 1] = dist_matrix[1, 0] = 8.0
        dist_matrix[0, 2] = dist_matrix[2, 0] = 9.0
        dist_matrix[1, 2] = dist_matrix[2, 1] = 1.0
        # region B (rows 3-5): 6 is close to both 4 and 5
        dist_matrix[3, 4] = dist_matrix[4, 3] = 7.0
        dist_matrix[3, 5] = dist_matrix[5, 3] = 2.0
        dist_matrix[4, 5] = dist_matrix[5, 4] = 2.0
        label_to_index = build_label_to_index([f'naive_frame_01_pixel_{p}' for p in range(1, 7)])

        df_r, shapes = pick_representative_shapes(df, dist_matrix, label_to_index, masks_dir, 'cell', n_regions=2, half_width=20)

        assert len(shapes) == 2
        assert set(shapes['pixel_id']) == {2, 6}, f"expected the real-distance medoids {{2, 6}}, got {set(shapes['pixel_id'])}"
        for _, row in shapes.iterrows():
            assert row['crop'].shape == (40, 40)
            assert (row['crop'] == row['pixel_id']).sum() == 100
            medoid_in_df = df_r[df_r['pixel_id'] == row['pixel_id']].iloc[0]
            assert row['region'] == medoid_in_df['region']
            assert (row['dim_0'], row['dim_1']) == (medoid_in_df['dim_0'], medoid_in_df['dim_1'])

        print("PASS: pick_representative_shapes picks each region's real-distance medoid, not its 2D-centroid cell")


def test_plot_embedding_by_region_runs_without_error():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    n = 20
    df = pd.DataFrame({
        'dim_0': rng.normal(0, 1, n), 'dim_1': rng.normal(0, 1, n),
        'region': [i % 2 for i in range(n)],
    })

    fig = plot_embedding_by_region(df, 'UMAP', 'cell morphology (representative regions)')
    assert fig is not None
    plt.close(fig)

    shapes = pd.DataFrame({'region': [0, 1], 'dim_0': [0.5, -0.5], 'dim_1': [0.1, 0.2]})
    fig = plot_embedding_by_region(df, 'UMAP', 'cell morphology (representative regions)', shapes)
    assert fig is not None
    plt.close(fig)

    print("PASS: plot_embedding_by_region runs without error")


def test_plot_representative_shapes_runs_without_error():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    shapes = pd.DataFrame({
        'region': [0, 1], 'condition': ['naive', 'naive'], 'frame': [1, 1], 'pixel_id': [1, 2],
        'crop': [np.zeros((10, 10), dtype=np.uint16), np.ones((10, 10), dtype=np.uint16)],
    })

    fig = plot_representative_shapes(shapes, 'cell morphology (representative regions)', n_regions=2)
    assert fig is not None
    plt.close(fig)

    print("PASS: plot_representative_shapes runs without error")


def test_plot_representative_shapes_handles_a_single_region():
    # a single-subplot figure (n_regions=1) returns a bare Axes, not an
    # array, from plt.subplots - must not crash when iterating over it
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    shapes = pd.DataFrame({
        'region': [0], 'condition': ['naive'], 'frame': [1], 'pixel_id': [1],
        'crop': [np.ones((10, 10), dtype=np.uint16)],
    })

    fig = plot_representative_shapes(shapes, 'cell morphology', n_regions=1)
    assert fig is not None
    plt.close(fig)

    print("PASS: plot_representative_shapes handles a single region without crashing")


def test_plot_representative_shapes_always_renders_n_regions_panels():
    # regression test: figure size must come from the REQUESTED n_regions,
    # not from however many regions `shapes` actually has - otherwise a
    # region missing its own representative shape (for any reason) would
    # silently shrink the whole image, making it a different size from
    # a sibling plot (e.g. the same analysis's other modality/embedding
    # method) that didn't lose a region.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    shapes = pd.DataFrame({
        'region': [0, 2, 4],   # regions 1 and 3 have no representative shape at all
        'crop': [np.ones((10, 10), dtype=np.uint16)] * 3,
    })

    full_shapes = pd.DataFrame({
        'region': [0, 1, 2, 3, 4],
        'crop': [np.ones((10, 10), dtype=np.uint16)] * 5,
    })

    fig_missing = plot_representative_shapes(shapes, 'cell morphology', n_regions=5)
    fig_full = plot_representative_shapes(full_shapes, 'cell morphology', n_regions=5)

    assert len(fig_missing.axes) == 5, f"expected 5 panels even with 2 regions missing, got {len(fig_missing.axes)}"
    assert fig_missing.get_size_inches().tolist() == fig_full.get_size_inches().tolist(), (
        "a figure with missing regions must be the exact same size as one with every region present"
    )

    missing_titles = [ax.get_title() for ax in fig_missing.axes]
    assert missing_titles == ['region 0', 'region 1', 'region 2', 'region 3', 'region 4']

    plt.close(fig_missing)
    plt.close(fig_full)

    print("PASS: plot_representative_shapes always renders n_regions panels, same size whether or not every region has a shape")


def test_region_colors_do_not_reuse_any_tab_color():
    # every analysis using this module already uses the full matplotlib
    # 'tab:*' palette elsewhere (condition/subclass/group colors) - a
    # region color identical to one of those would make two unrelated
    # categories look like the same thing across different plots
    tab_colors = {
        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
        '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
    }
    assert not (set(c.lower() for c in REGION_COLORS) & tab_colors), (
        "a REGION_COLORS entry collides with a standard matplotlib 'tab:*' color"
    )
    print("PASS: REGION_COLORS doesn't reuse any standard 'tab:*' color")


if __name__ == '__main__':
    test_assign_kmeans_regions_separates_well_separated_clusters()
    test_crop_cell_shape_isolates_only_the_requested_cell()
    test_crop_cell_shape_same_size_even_near_image_edge()
    test_crop_cell_shape_warns_when_half_width_too_small()
    test_build_label_to_index_keys_by_condition_frame_and_pixel_id()
    test_pick_region_medoid_uses_real_distance_not_2d_centroid()
    test_pick_region_medoid_distinguishes_conditions_with_same_frame_and_pixel_id()
    test_pick_region_medoid_raises_when_a_cell_is_missing_from_the_matrix()
    test_pick_representative_shapes_picks_each_regions_real_distance_medoid()
    test_plot_embedding_by_region_runs_without_error()
    test_plot_representative_shapes_runs_without_error()
    test_plot_representative_shapes_handles_a_single_region()
    test_plot_representative_shapes_always_renders_n_regions_panels()
    test_region_colors_do_not_reuse_any_tab_color()
    print("\nAll tests passed.")
