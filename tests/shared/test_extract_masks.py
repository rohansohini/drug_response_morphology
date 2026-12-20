'''
Run directly: python3 tests/shared/test_extract_masks.py
'''
import os
import sys
import shutil
import tempfile

import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from shared.cajal.extract_masks import extract_masks, extracted_mask_paths
import shared.cajal.extract_masks as extract_masks_module


def write_combined_tiff(path, cell_mask, nuc_mask):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tifffile.imwrite(path, np.stack([cell_mask, nuc_mask]).astype(np.uint16))


def make_selected_df(drug, frame, pixel_ids):
    return pd.DataFrame({
        'frame':    [frame] * len(pixel_ids),
        'pixel_id': pixel_ids,
        'sampled':  [True] * len(pixel_ids),
    })


def test_extract_masks_filters_to_sampled_pixels_and_pads():
    tmp = tempfile.mkdtemp()
    try:
        combined_dir = os.path.join(tmp, 'combined')
        out_dir      = os.path.join(tmp, 'out')

        cell_mask = np.array([[1, 2], [0, 3]])
        nuc_mask  = np.array([[1, 2], [0, 3]])
        write_combined_tiff(os.path.join(combined_dir, 'naive_frame_01_mask.tiff'), cell_mask, nuc_mask)

        df = make_selected_df('naive', 1, [1, 3])   # pixel_id 2 not selected
        extract_masks(df, 'naive', combined_dir, out_dir, n_jobs=1, pad_size=1)

        cell_path, nuc_path = extracted_mask_paths('naive', 1, out_dir)
        out_cell = tifffile.imread(cell_path)
        out_nuc  = tifffile.imread(nuc_path)

        # padded by 1 on every side: (2,2) -> (4,4)
        assert out_cell.shape == (4, 4)
        # pixel_id 2 zeroed out, 1 and 3 kept
        assert set(np.unique(out_cell)) == {0, 1, 3}
        assert set(np.unique(out_nuc)) == {0, 1, 3}

        print("PASS: extract_masks keeps only sampled pixel_ids and pads as configured")
    finally:
        shutil.rmtree(tmp)


def _set_mtimes(combined_path, cell_path, nuc_path, input_is_newer):
    # explicit mtimes 1 hour apart, so the tests don't depend on filesystem
    # timestamp resolution
    old, new = 1_700_000_000, 1_700_003_600
    cache_t, input_t = (old, new) if input_is_newer else (new, old)
    os.utime(combined_path, (input_t, input_t))
    os.utime(cell_path, (cache_t, cache_t))
    os.utime(nuc_path,  (cache_t, cache_t))


class _forbid_extraction:
    '''Context manager: any call to extract_frame_masks fails the test.'''
    def __enter__(self):
        self._orig = extract_masks_module.extract_frame_masks
        def _raise(*args, **kwargs):
            raise AssertionError(f"expected the cached frame to be reused, but it was re-extracted: {args[:2]}")
        extract_masks_module.extract_frame_masks = _raise
    def __exit__(self, *exc):
        extract_masks_module.extract_frame_masks = self._orig
        return False


def test_extract_masks_skips_frames_whose_output_is_up_to_date():
    tmp = tempfile.mkdtemp()
    try:
        combined_dir  = os.path.join(tmp, 'combined')
        out_dir       = os.path.join(tmp, 'out')
        combined_path = os.path.join(combined_dir, 'naive_frame_01_mask.tiff')

        cell_mask = np.array([[1, 2], [0, 3]])
        nuc_mask  = np.array([[1, 2], [0, 3]])
        write_combined_tiff(combined_path, cell_mask, nuc_mask)

        df = make_selected_df('naive', 1, [1, 2, 3])
        extract_masks(df, 'naive', combined_dir, out_dir, n_jobs=1, pad_size=0)

        cell_path, nuc_path = extracted_mask_paths('naive', 1, out_dir)
        _set_mtimes(combined_path, cell_path, nuc_path, input_is_newer=False)
        first_cell_mtime = os.path.getmtime(cell_path)
        first_nuc_mtime  = os.path.getmtime(nuc_path)

        # cache is newer than its combined TIFF and both layers' pixel_ids
        # match the selection - extraction must not run at all
        with _forbid_extraction():
            extract_masks(df, 'naive', combined_dir, out_dir, n_jobs=1, pad_size=0)

        assert os.path.getmtime(cell_path) == first_cell_mtime
        assert os.path.getmtime(nuc_path)  == first_nuc_mtime
        print("PASS: extract_masks skips a frame whose extracted masks are newer than their input and match the selection")
    finally:
        shutil.rmtree(tmp)


def test_extract_masks_re_extracts_when_combined_tiff_is_newer_than_cache():
    # the combined segmentation was rewritten upstream (e.g.
    # process_imaging_data rerun) AFTER the masks were extracted - same
    # pixel_ids, different shapes. Only an mtime check can catch this.
    # Only the NUCLEUS layer changes here, so the cell file's pixel_ids
    # alone would wrongly say the cache is fine.
    tmp = tempfile.mkdtemp()
    try:
        combined_dir  = os.path.join(tmp, 'combined')
        out_dir       = os.path.join(tmp, 'out')
        combined_path = os.path.join(combined_dir, 'naive_frame_01_mask.tiff')

        cell_mask = np.array([[1, 1, 0], [0, 3, 3]])
        nuc_mask  = np.array([[1, 0, 0], [0, 3, 0]])
        write_combined_tiff(combined_path, cell_mask, nuc_mask)

        df = make_selected_df('naive', 1, [1, 3])
        extract_masks(df, 'naive', combined_dir, out_dir, n_jobs=1, pad_size=0)
        cell_path, nuc_path = extracted_mask_paths('naive', 1, out_dir)

        new_nuc_mask = np.array([[1, 1, 0], [0, 3, 3]])   # same ids, new shapes
        write_combined_tiff(combined_path, cell_mask, new_nuc_mask)
        _set_mtimes(combined_path, cell_path, nuc_path, input_is_newer=True)

        extract_masks(df, 'naive', combined_dir, out_dir, n_jobs=1, pad_size=0)

        assert np.array_equal(tifffile.imread(nuc_path), new_nuc_mask), (
            "expected the nucleus mask to be re-extracted from the newer combined TIFF"
        )
        assert os.path.getmtime(cell_path) > os.path.getmtime(combined_path)
        assert os.path.getmtime(nuc_path)  > os.path.getmtime(combined_path)
        print("PASS: extract_masks re-extracts a frame whose combined mask TIFF is newer than the cached masks")
    finally:
        shutil.rmtree(tmp)


def test_extract_masks_re_extracts_when_only_nucleus_pixel_ids_are_stale():
    # the cached CELL file's pixel_ids match the current selection, the
    # cache is newer than its combined TIFF, but the cached NUCLEUS file
    # carries a stale pixel_id set (e.g. a partial/interrupted earlier run,
    # or an older selection that only the nucleus output kept). The old
    # cell-only check reused this; it must now be re-extracted.
    tmp = tempfile.mkdtemp()
    try:
        combined_dir  = os.path.join(tmp, 'combined')
        out_dir       = os.path.join(tmp, 'out')
        combined_path = os.path.join(combined_dir, 'naive_frame_01_mask.tiff')

        cell_mask = np.array([[1, 2], [0, 3]])
        nuc_mask  = np.array([[1, 2], [0, 3]])
        write_combined_tiff(combined_path, cell_mask, nuc_mask)

        df = make_selected_df('naive', 1, [1, 3])
        extract_masks(df, 'naive', combined_dir, out_dir, n_jobs=1, pad_size=0)
        cell_path, nuc_path = extracted_mask_paths('naive', 1, out_dir)
        assert set(np.unique(tifffile.imread(cell_path))) == {0, 1, 3}

        # overwrite only the nucleus output with a stale selection {1}
        tifffile.imwrite(nuc_path, np.array([[1, 0], [0, 0]]).astype(np.uint16))
        _set_mtimes(combined_path, cell_path, nuc_path, input_is_newer=False)

        extract_masks(df, 'naive', combined_dir, out_dir, n_jobs=1, pad_size=0)

        out_nuc = tifffile.imread(nuc_path)
        assert set(np.unique(out_nuc)) == {0, 1, 3}, (
            f"expected the stale nucleus cache to be re-extracted with {{0, 1, 3}}, got {set(np.unique(out_nuc))}"
        )
        print("PASS: extract_masks re-extracts a frame whose cached NUCLEUS pixel_ids are stale (cell ids unchanged)")
    finally:
        shutil.rmtree(tmp)


def test_extract_masks_re_extracts_a_frame_whose_cached_selection_is_stale():
    # simulates the real failure mode: masks were extracted once for an
    # OLDER selected set (e.g. before an upstream metadata fix), and the
    # cache was never invalidated because the files still exist on disk -
    # extract_masks must notice the cached file's own baked-in pixel_ids
    # no longer match the CURRENT df and re-extract, not silently reuse
    # a selection that's gone stale
    tmp = tempfile.mkdtemp()
    try:
        combined_dir = os.path.join(tmp, 'combined')
        out_dir      = os.path.join(tmp, 'out')

        cell_mask = np.array([[1, 2], [0, 3]])
        nuc_mask  = np.array([[1, 2], [0, 3]])
        write_combined_tiff(os.path.join(combined_dir, 'naive_frame_01_mask.tiff'), cell_mask, nuc_mask)

        # first run: only pixel_id 1 selected
        stale_df = make_selected_df('naive', 1, [1])
        extract_masks(stale_df, 'naive', combined_dir, out_dir, n_jobs=1, pad_size=0)

        cell_path, nuc_path = extracted_mask_paths('naive', 1, out_dir)
        assert set(np.unique(tifffile.imread(cell_path))) == {0, 1}

        # second run: selection changed upstream to include 1 AND 3 - the
        # cached file from the first run is now stale
        fresh_df = make_selected_df('naive', 1, [1, 3])
        extract_masks(fresh_df, 'naive', combined_dir, out_dir, n_jobs=1, pad_size=0)

        out_cell = tifffile.imread(cell_path)
        assert set(np.unique(out_cell)) == {0, 1, 3}, (
            f"expected the stale cache to be re-extracted with the current selection {{0, 1, 3}}, "
            f"got {set(np.unique(out_cell))}"
        )
        print("PASS: extract_masks re-extracts a frame whose cached selection no longer matches df")
    finally:
        shutil.rmtree(tmp)


if __name__ == '__main__':
    test_extract_masks_filters_to_sampled_pixels_and_pads()
    test_extract_masks_skips_frames_whose_output_is_up_to_date()
    test_extract_masks_re_extracts_when_combined_tiff_is_newer_than_cache()
    test_extract_masks_re_extracts_when_only_nucleus_pixel_ids_are_stale()
    test_extract_masks_re_extracts_a_frame_whose_cached_selection_is_stale()
    print("\nAll tests passed.")
