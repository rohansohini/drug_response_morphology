'''
Tests for join_data(): the cell <-> nucleus merge must never change the
number of cell rows. If two nuclei share the exact same (frame, track,
x_coord, y_coord) key, a plain left join would silently duplicate the
matching cell row - it must raise instead.

Run directly: python3 tests/process_imaging_data/test_join_data.py
'''
import os
import sys

import numpy as np
import pandas as pd

ANALYSIS_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'process_imaging_data')
sys.path.insert(0, ANALYSIS_DIR)
from pipeline.join_data import join_data


def make_cell_df():
    return pd.DataFrame({
        'frame':     [1, 1],
        'track':     [1, 1],
        'x_coord':   [10.0, 30.0],
        'y_coord':   [20.0, 40.0],
        'pixel_id':  [5, 6],
        'pixel_dup': [False, False],
    })


def make_nuc_df(rows):
    return pd.DataFrame({
        'frame':          [r[0] for r in rows],
        'track':          [r[1] for r in rows],
        'x_coord':        [r[2] for r in rows],
        'y_coord':        [r[3] for r in rows],
        'pixel_idx_list': [np.array([[0, 0], [0, 1]]) for _ in rows],
    })


def test_normal_join_keeps_one_row_per_cell():
    nuc_df = make_nuc_df([(1, 1, 10.0, 20.0), (1, 1, 30.0, 40.0)])
    merged = join_data(make_cell_df(), nuc_df)
    assert len(merged) == 2
    assert merged['has_mask'].all()
    print("PASS: a normal one-nucleus-per-cell join keeps exactly one row per cell")


def test_duplicate_nucleus_coordinates_raise_instead_of_duplicating_cell():
    # two nuclei with the exact same (frame, track, x, y) key - the first cell
    # would match both and be silently duplicated by a plain left join
    nuc_df = make_nuc_df([(1, 1, 10.0, 20.0), (1, 1, 10.0, 20.0), (1, 1, 30.0, 40.0)])
    try:
        merged = join_data(make_cell_df(), nuc_df)
    except (pd.errors.MergeError, AssertionError) as e:
        assert 'many-to-one' in str(e) or 'row count' in str(e), str(e)
        print("PASS: duplicate nucleus coordinates raise instead of silently duplicating a cell row")
        return
    raise AssertionError(f"expected join_data to raise on duplicate nucleus keys, got {len(merged)} rows")


if __name__ == '__main__':
    test_normal_join_keeps_one_row_per_cell()
    test_duplicate_nucleus_coordinates_raise_instead_of_duplicating_cell()
    print("\nAll tests passed.")
