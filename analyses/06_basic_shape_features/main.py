import os
import sys

import pandas as pd

# repo root (where shared/ lives) is two levels up from this analysis's
# own directory - add it to sys.path so `shared.*` imports resolve when
# this is run directly as `python main.py`, regardless of invocation cwd
# (Python always puts the executed script's own directory on sys.path,
# so imports already resolve correctly either way - but config.OUTPUT_DIR
# et al are cwd-relative, not script-relative, so they do NOT without the
# re-anchoring below)
ANALYSIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT    = os.path.abspath(os.path.join(ANALYSIS_DIR, '..', '..'))
sys.path.insert(0, REPO_ROOT)

import config
from shared.load_all_cells import load_all_cells
from shared.shape_features import extract_condition_shape_features

# config.py's OUTPUT_DIR is a relative path, which Python resolves against
# the current working directory at runtime, not this script's own
# location - if main.py is ever invoked as
# `python analyses/06_basic_shape_features/main.py` from somewhere else
# (e.g. the repo root) rather than `cd`-ing into this directory first,
# that path would silently resolve under the WRONG directory, including
# possibly colliding with another analysis's output. Re-anchor it to this
# script's own directory, same as every notebook already does.
# config.output_dir()/shape_features_csv_path() both derive from this
# one variable, so re-anchoring it here is enough for every condition's
# own subtree too.
config.OUTPUT_DIR = os.path.join(ANALYSIS_DIR, config.OUTPUT_DIR)


def process_condition(condition: str, drug: str, frames: list[int] | None) -> None:
    '''
    No mask extraction, no CAJAL run - just: load this condition's own
    metadata (for a progress report only; regionprops_table reads
    labeled pixel values straight off the combined mask TIFFs, so it
    never actually needs a metadata DataFrame as input), extract basic
    shape features for every available frame, and save the result as
    this condition's own {condition}_shape_features.csv - the role
    CAJAL's own distance-matrix CSV plays for every other analysis.

    Inputs:
        condition: key into config.CONDITIONS
        drug:      config.CONDITIONS[condition]['drug']
        frames:    config.CONDITIONS[condition]['frames'] - an explicit
                   frame list (vem_1uM_144hrsbefore: frame 1 only), or
                   None to use every frame with a combined mask file
                   under config.COMBINED_MASKS_DIR (naive, vem_1uM - see
                   config.py's own comment on why these use their
                   ENTIRE available timecourse rather than a capped
                   window)
    '''
    out_dir = config.output_dir(condition)
    os.makedirs(out_dir, exist_ok=True)

    print(f"[1/2] ({condition}) Loading metadata...")
    metadata_csv_path = config.metadata_csv_path(drug)
    full_metadata = pd.read_csv(metadata_csv_path)
    # report_frames: an explicit cap for vem_1uM_144hrsbefore, or every
    # frame this condition's full metadata actually has for naive/vem_1uM
    # - just for the progress report below, not passed on to
    # extract_condition_shape_features (which discovers its own frame
    # list straight from the combined mask TIFFs when frames=None, not
    # from metadata.csv's own frame column - see that function's own
    # docstring for why a frame can be in one but not the other)
    report_frames = frames if frames is not None else sorted(full_metadata['frame'].unique().tolist())
    selected = load_all_cells(metadata_csv_path, report_frames, drug)
    print(f"  {len(selected)} has_mask=True cell(s) across frames {sorted(selected['frame'].unique())}")

    print(f"\n[2/2] ({condition}) Extracting basic shape features (area, eccentricity, solidity)...")
    features = extract_condition_shape_features(drug, condition, config.COMBINED_MASKS_DIR, frames=frames)
    n_frames = features['frame'].nunique() if not features.empty else 0
    print(f"  Extracted shape features for {len(features)} (modality, cell) row(s) across {n_frames} frame(s)")

    out_path = config.shape_features_csv_path(condition)
    features.to_csv(out_path, index=False)
    print(f"  Saved to {out_path}")


def main():
    for condition, info in config.CONDITIONS.items():
        print(f"=== {condition} ({info['drug']}) ===")
        process_condition(condition, info['drug'], info['frames'])
        print()

    print("Done.")


if __name__ == '__main__':
    main()
