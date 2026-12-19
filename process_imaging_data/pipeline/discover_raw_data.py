import glob
import os
import re

###### Output:
#  - track_table_files:       {track_number: path to that track's track_table_*.mat}
#  - segmentation_info_files: {track_number: path to that track's segmentation_info_*.mat}


def _glob_one(dir_path: str, pattern: str) -> str:
    '''
    Glob a directory for exactly one file matching pattern. Raises if zero
    or more than one match, rather than silently picking one.

    Inputs:
        dir_path: directory to search
        pattern:  glob pattern (e.g. 'track_table_*.mat')
    Outputs:
        the single matching file's path
    '''
    matches = sorted(glob.glob(os.path.join(dir_path, pattern)))
    assert len(matches) == 1, (
        f"expected exactly one file matching '{pattern}' in {dir_path}, "
        f"found {len(matches)}: {matches}"
    )
    return matches[0]


def discover_tracks(drug_dir: str) -> tuple[dict[int, str], dict[int, str]]:
    '''
    Discover each track's track_table and segmentation_info .mat files from
    the Cropped_XX/ folder layout.

    The XX in a Cropped_XX folder name is the only reliable track number -
    the numbers embedded in the track_table_*.mat and segmentation_info_*.mat
    filenames inside that folder do not reliably match the folder's own
    number, so each file is found by globbing for its pattern within the
    folder (expecting exactly one match) rather than by constructing an
    exact filename from the track number.

    Folders matching Cropped_* but not Cropped_<digits> (e.g. a
    Cropped_matlab_only scratch folder sitting alongside the real ones)
    are not track data and are skipped rather than treated as an error.

    Inputs:
        drug_dir: path to one drug's raw data root (contains Cropped_XX/ folders)
    Outputs:
        track_table_files:       {track_number: path to track_table_*.mat}
        segmentation_info_files: {track_number: path to segmentation_info_*.mat}
    '''
    all_cropped_dirs = glob.glob(os.path.join(drug_dir, 'Cropped_*'))
    numbered_dirs = [
        d for d in all_cropped_dirs
        if re.match(r'Cropped_\d+$', os.path.basename(d))
    ]
    assert numbered_dirs, f"no Cropped_XX (numbered) folders found under {drug_dir}"

    # sort by the NUMERIC track number (1, 2, ..., 10, 11, ...), not by
    # folder name as a string - these folder names are not zero-padded,
    # so a plain string sort would instead give 1, 10, 11, ..., 19, 2,
    # 20, ... This order is exactly the row order load_track_table
    # concatenates tracks in, and make_master_ids then assigns each
    # row's globally-unique node_id purely from its row position - so a
    # wrong (non-numeric) track order here would silently reassign every
    # cell's node_id, and in turn (via append_labels.py's row-position
    # match against cloneClassification) could silently attach the wrong
    # fate label to cells from every track but the first.
    cropped_dirs = sorted(
        numbered_dirs,
        key=lambda d: int(re.match(r'Cropped_(\d+)$', os.path.basename(d)).group(1)),
    )

    track_table_files       = {}
    segmentation_info_files = {}

    for cropped_dir in cropped_dirs:
        track = int(re.match(r'Cropped_(\d+)$', os.path.basename(cropped_dir)).group(1))

        track_table_files[track]       = _glob_one(cropped_dir, 'track_table_*.mat')
        segmentation_info_files[track] = _glob_one(cropped_dir, 'segmentation_info_*.mat')

    return track_table_files, segmentation_info_files
