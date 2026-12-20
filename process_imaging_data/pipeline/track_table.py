import numpy as np
import pandas as pd
from scipy.io import loadmat

###### Track Table Column Reference (raw .mat file):
#  - Column 0:  Node ID (unique within a track)
#  - Column 1:  Frame number (1-indexed)
#  - Column 3:  Predecessor node ID (within-track)
#  - Column 4:  Nucleus x-coordinate (1-indexed)
#  - Column 5:  Nucleus y-coordinate (1-indexed)
#  - Column 9:  Lineage ID (unique within a track)

###### Output Columns:
#  - frame:        frame number (1-indexed)
#  - node_id:      globally unique node ID across all tracks
#  - pred_node_id: globally unique predecessor node ID (0 for root nodes)
#  - lin_id:       globally unique lineage ID across all tracks
#  - x_coord:      nucleus x-coordinate (0-indexed)
#  - y_coord:      nucleus y-coordinate (0-indexed)
#  - track:        track number (1-indexed)


def load_track(file_path: str, track: int) -> pd.DataFrame:
    '''
    Load a single .mat track table and return a tidy DataFrame.

    Inputs:
        file_path: path to the .mat file
        track:     this file's track number - passed in explicitly (from
                   its Cropped_XX folder name, see discover_raw_data.py)
                   rather than parsed from the filename, since the number
                   embedded in track_table_*.mat filenames is not
                   reliably correct
    Outputs:
        df: cleaned DataFrame with columns [frame, node_id, pred_node_id, lin_id, x_coord, y_coord, track]
    '''
    raw = loadmat(file_path)
    df  = pd.DataFrame(raw['track_table'])

    # raw column index -> output name; only these columns are used downstream
    used_cols = {
        0: 'node_id',
        1: 'frame',
        3: 'pred_node_id',
        4: 'x_coord',
        5: 'y_coord',
        9: 'lin_id',
    }
    missing_cols = [c for c in used_cols if c not in df.columns]
    assert not missing_cols, (
        f"{file_path}: track_table has {df.shape[1]} column(s); expected raw column index(es) "
        f"{missing_cols} to exist (needed for {[used_cols[c] for c in missing_cols]})"
    )

    # drop rows with a NaN in a column we actually USE - a blanket dropna()
    # over every raw column would also drop otherwise-valid cells whose only
    # NaN is in an unused column
    n_before        = len(df)
    n_blanket_kept  = len(df.dropna())
    df              = df.dropna(subset=list(used_cols))
    n_dropped       = n_before - len(df)
    n_rescued       = len(df) - n_blanket_kept
    if n_dropped or n_rescued:
        print(f"  track {track}: dropped {n_dropped}/{n_before} row(s) with NaN in a used column "
              f"{list(used_cols)}; kept {n_rescued} row(s) whose only NaN was in an unused column "
              f"(a blanket dropna() would have dropped these too)")

    # rename only the columns we need; drop the rest
    df = df.rename(columns=used_cols)[['frame', 'node_id', 'pred_node_id', 'lin_id', 'x_coord', 'y_coord']]

    df = df.astype({
        'frame':        'int32',
        'node_id':      'int32',
        'pred_node_id': 'int32',
        'lin_id':       'int32',
        'x_coord':      'float64',
        'y_coord':      'float64',
    })

    # convert coordinates from 1-indexed (MATLAB) to 0-indexed (Python)
    df['x_coord'] = df['x_coord'] - 1
    df['y_coord'] = df['y_coord'] - 1

    df['track'] = track

    return df


def make_master_ids(df: pd.DataFrame) -> pd.DataFrame:
    '''
    Replace within-track IDs with IDs that are unique across the entire dataset.

    node_id is reassigned globally by row position. lin_id is shifted by a
    running per-track offset (a constant shift preserves uniqueness
    regardless of any dropped rows). pred_node_id is resolved via an
    explicit old-node_id -> new-node_id lookup per track, NOT a fixed
    offset: load_track()'s dropna() can remove rows and leave gaps in a
    track's raw node_id numbering, and a fixed offset assumes no gaps -
    it silently mis-resolves any pred_node_id referencing a row after one.

    Inputs:
        df: concatenated track DataFrame (must have: node_id, pred_node_id, lin_id, track)
    Outputs:
        df: same DataFrame with globally unique node_id, pred_node_id, lin_id
    '''
    df = df.copy()

    # raw, track-local node_id - node_id is about to be overwritten below,
    # so pred_node_id (which references this raw numbering) must be
    # resolved against it before that happens
    local_node_id = df['node_id'].copy()

    # assign globally unique node_ids using row index (1-indexed)
    df['node_id'] = df.index + 1

    lin_offset = 0

    for track in np.unique(df['track']):
        mask = df['track'] == track

        # a duplicated raw node_id would make the dict below silently keep
        # only one of the rows, so a child could resolve to the WRONG parent
        dup_ids = local_node_id[mask][local_node_id[mask].duplicated()]
        assert dup_ids.empty, (
            f"track {track}: raw node_id value(s) {sorted(dup_ids.unique().tolist())} appear more "
            f"than once within this track - node_id must be unique within a track, otherwise "
            f"pred_node_id cannot be resolved to a single parent row"
        )

        local_to_global = dict(zip(local_node_id[mask], df.loc[mask, 'node_id']))

        raw_pred = df.loc[mask, 'pred_node_id']
        non_root = raw_pred[raw_pred != 0]
        missing  = non_root[~non_root.isin(local_to_global)]
        assert missing.empty, (
            f"track {track}: pred_node_id value(s) {sorted(missing.unique().tolist())} "
            f"reference a node_id not present among this track's own (post-dropna) rows - "
            f"the true parent row was dropped, so this child's lineage can't be resolved"
        )

        df.loc[mask, 'pred_node_id'] = raw_pred.map(
            lambda pid: 0 if pid == 0 else local_to_global[pid]
        ).astype('int32')

        # offset lin_id
        df.loc[mask, 'lin_id'] = df.loc[mask, 'lin_id'] + lin_offset
        lin_offset = df.loc[mask, 'lin_id'].max()

    return df


def load_track_table(track_files: dict[int, str]) -> pd.DataFrame:
    '''
    Load, concatenate, and assign master IDs across all track tables.

    Inputs:
        track_files: {track_number: path to that track's track_table_*.mat}
                     (see discover_raw_data.discover_tracks)
    Outputs:
        df: master DataFrame with columns [frame, node_id, pred_node_id, lin_id, x_coord, y_coord, track]
    '''
    # load and concatenate all tracks
    df = pd.concat(
        [load_track(fp, track) for track, fp in track_files.items()],
        ignore_index=True
    )

    # replace within-track IDs with dataset-wide unique IDs
    df = make_master_ids(df)

    return df