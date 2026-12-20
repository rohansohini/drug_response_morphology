import os
import numpy as np
import pandas as pd
import tifffile

from tqdm import tqdm
from joblib import Parallel, delayed

###### Selection logic lives in pipeline/select_cells.py - this function
#  itself doesn't care how the selection was made, it just needs a
#  DataFrame with a 'sampled' column.

###### Output:
#  - two single-layer TIFFs per frame (cell, nuc), zeroed to only the
#    pixel_ids where df['sampled'] is True
#  - saved to out_dir/cell/ and out_dir/nuc/


def extracted_mask_paths(drug: str, frame: int, out_dir: str) -> tuple[str, str]:
    '''
    Where extract_frame_masks writes (or has already written) a given
    frame's extracted cell/nuc masks - shared with extract_masks' own
    cache-staleness check so the two can't drift apart.
    '''
    cell_path = os.path.join(out_dir, 'cell', f"{drug}_frame_{str(frame).zfill(2)}_cell_mask_sampled.tiff")
    nuc_path  = os.path.join(out_dir, 'nuc',  f"{drug}_frame_{str(frame).zfill(2)}_nuc_mask_sampled.tiff")
    return cell_path, nuc_path


def combined_mask_path(drug: str, frame: int, combined_masks_dir: str) -> str:
    '''
    The combined 2-layer (cell, nuc) mask TIFF a frame's extracted masks are
    read from - shared by extract_frame_masks and the cache-staleness check
    so the two can't drift apart.
    '''
    return os.path.join(combined_masks_dir, f"{drug}_frame_{str(frame).zfill(2)}_mask.tiff")


def _extracted_pixel_ids(mask_path: str) -> set:
    '''
    The set of pixel_ids actually baked into an already-extracted mask
    TIFF - every non-zero label value in it (extract_frame_masks never
    zeroes out a sampled cell's own label, only unsampled ones), so this
    recovers exactly the sampled_ids that file was extracted with,
    without needing a separate sidecar record of that set.
    '''
    arr = tifffile.imread(mask_path)
    ids = np.unique(arr)
    return set(ids[ids != 0].tolist())


def _frame_needs_extraction(
    df: pd.DataFrame,
    drug: str,
    frame: int,
    combined_masks_dir: str,
    out_dir: str,
) -> bool:
    '''
    Whether a frame's extracted cell/nuc masks need to be (re)written: either
    cached file is missing, either is older than the combined mask TIFF it
    was extracted from, or either file's baked-in pixel_id set differs from
    the pixel_ids currently selected for that frame in df.

    Inputs:
        df:                 metadata DataFrame (must have: frame, pixel_id, sampled)
        drug:               drug condition name
        frame:              frame number
        combined_masks_dir: directory containing combined {drug}_frame_YY_mask.tiff files
        out_dir:            output directory for extracted masks
    Outputs:
        True if the frame must be re-extracted
    '''
    cell_path, nuc_path = extracted_mask_paths(drug, frame, out_dir)
    if not (os.path.exists(cell_path) and os.path.exists(nuc_path)):
        return True

    in_path    = combined_mask_path(drug, frame, combined_masks_dir)
    in_mtime   = os.path.getmtime(in_path)
    if in_mtime > os.path.getmtime(cell_path) or in_mtime > os.path.getmtime(nuc_path):
        print(f"  {drug} frame {frame}: cached masks are stale (combined mask TIFF is newer) - re-extracting")
        return True

    expected_ids = set(df[(df['frame'] == frame) & (df['sampled'])]['pixel_id'].values)
    for layer, path in (('cell', cell_path), ('nuc', nuc_path)):
        if _extracted_pixel_ids(path) != expected_ids:
            print(f"  {drug} frame {frame}: cached {layer} mask is stale (selected cells changed) - re-extracting")
            return True

    return False


def extract_frame_masks(
    drug: str,
    frame: int,
    sampled_ids: set,
    combined_masks_dir: str,
    out_dir: str,
    pad_size: int,
) -> None:
    '''
    Load a combined 2-layer TIFF, zero out non-selected pixels, pad with zeros,
    and save separate cell and nuclear single-layer TIFFs.

    Inputs:
        drug:               drug condition name
        frame:              frame number
        sampled_ids:        set of pixel_ids to keep
        combined_masks_dir: directory containing combined {drug}_frame_YY_mask.tiff files
        out_dir:            output directory for extracted masks
        pad_size:           number of zero-padding pixels added to each side
    '''
    in_path  = combined_mask_path(drug, frame, combined_masks_dir)
    combined = tifffile.imread(in_path)

    cell_mask = combined[0]
    nuc_mask  = combined[1]

    # zero out any pixels not in the selected set
    sampled_arr = np.array(list(sampled_ids))
    cell_mask   = np.where(np.isin(cell_mask, sampled_arr), cell_mask, 0)
    nuc_mask    = np.where(np.isin(nuc_mask,  sampled_arr), nuc_mask,  0)

    # preserve original dtype
    cell_mask = cell_mask.astype(combined.dtype)
    nuc_mask  = nuc_mask.astype(combined.dtype)

    # pad with zeros on all sides
    cell_mask = np.pad(cell_mask, pad_width=pad_size, mode='constant', constant_values=0)
    nuc_mask  = np.pad(nuc_mask,  pad_width=pad_size, mode='constant', constant_values=0)

    cell_path, nuc_path = extracted_mask_paths(drug, frame, out_dir)
    tifffile.imwrite(cell_path, cell_mask)
    tifffile.imwrite(nuc_path, nuc_mask)


def extract_masks(
    df: pd.DataFrame,
    drug: str,
    combined_masks_dir: str,
    out_dir: str,
    n_jobs: int = 8,
    pad_size: int = 0,
) -> None:
    '''
    For each frame, extract selected cell and nuclear masks from the combined TIFFs.

    Inputs:
        df:                 metadata DataFrame (must have: frame, pixel_id, sampled)
        drug:               drug condition name
        combined_masks_dir: directory containing combined {drug}_frame_YY_mask.tiff files
        out_dir:            output directory for extracted masks
        n_jobs:             number of parallel jobs (default 8)
        pad_size:           number of zero-padding pixels added to each side (default 0)
    '''
    os.makedirs(os.path.join(out_dir, 'cell'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'nuc'), exist_ok=True)

    frames = sorted(df['frame'].unique())

    # skip a frame only if its extracted masks are already on disk AND are
    # still valid for the current inputs, so a rerun that's only after a new
    # downstream step (e.g. PHATE) doesn't redo this frame-by-frame mask work
    # for nothing. Two independent staleness checks, either of which forces
    # re-extraction:
    #  1. mtime: same rule as shared.cajal.run_cajal.needs_recompute - if the
    #     combined mask TIFF this frame is extracted from is newer than
    #     EITHER cached output (e.g. process_imaging_data was rerun and
    #     rewrote the segmentation), the cache is stale even if the selected
    #     pixel_ids happen to be identical.
    #  2. pixel_ids: if the upstream metadata/selection changed since the
    #     last run (e.g. a has_mask fix) without the combined TIFF itself
    #     changing, the cached files' own baked-in pixel_id sets no longer
    #     match what's currently selected. BOTH the cell and nucleus layers
    #     are checked - both are labelled by the same pixel_id and both feed
    #     their own CAJAL run, so a stale nucleus file must not be reused
    #     just because the cell file happens to be current.
    frames_to_extract = []
    for frame in frames:
        if _frame_needs_extraction(df, drug, frame, combined_masks_dir, out_dir):
            frames_to_extract.append(frame)

    n_skipped = len(frames) - len(frames_to_extract)
    if n_skipped:
        print(f"  Skipping {n_skipped}/{len(frames)} frame(s) ({drug}): already extracted and up to date")

    Parallel(n_jobs=n_jobs)(
        delayed(extract_frame_masks)(
            drug, frame,
            set(df[(df['frame'] == frame) & (df['sampled'])]['pixel_id'].values),
            combined_masks_dir, out_dir, pad_size
        )
        for frame in tqdm(frames_to_extract, desc=f'  Extracting masks ({drug})')
    )
