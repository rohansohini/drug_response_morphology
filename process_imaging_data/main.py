import os
import sys
import time
import traceback

import config
from pipeline.discover_raw_data  import discover_tracks
from pipeline.track_table        import load_track_table
from pipeline.append_labels      import append_labels
from pipeline.load_nuclear_data  import load_nuclear_data
from pipeline.pixel_ids          import add_pixel_ids
from pipeline.join_data          import join_data
from pipeline.build_masks        import build_masks
from pipeline.combine_tracks     import combine_tracks
from pipeline.utils.image_utils  import save_failure_examples

# config.py's PROCESSED_DATA_DIR/COMBINED_MASKS_DIR are relative paths,
# which Python resolves against the current working directory at runtime,
# not this script's own location - if main.py is ever invoked as
# `python process_imaging_data/main.py` from somewhere else (e.g.
# the repo root) rather than `cd`-ing into this directory first, those
# paths would silently resolve under the wrong directory. Re-anchor them
# to this script's own directory, same as every other analysis's main.py.
ANALYSIS_DIR = os.path.dirname(os.path.abspath(__file__))
config.PROCESSED_DATA_DIR = os.path.join(ANALYSIS_DIR, config.PROCESSED_DATA_DIR)
config.COMBINED_MASKS_DIR = os.path.join(ANALYSIS_DIR, config.COMBINED_MASKS_DIR)


def process_drug(drug: str, drug_dir: str, day0_frame: int) -> None:
    '''
    Run the full pipeline for a single drug condition.

    Inputs:
        drug:       drug condition name (e.g. 'naive', 'vemurafenib')
        drug_dir:   path to this drug's raw data root (contains Cropped_XX/,
                    Output_Segmentation/, clone_kmeans_id.mat - see config.DRUG_DIRS)
        day0_frame: frame number (1-indexed) this drug was added on - see
                    config.DAY0_FRAMES
    '''
    print(f"\n{'='*50}")
    print(f"Processing: {drug}")
    print(f"{'='*50}")
    t_start = time.time()

    # --- paths ---
    seg_mask_dir = drug_dir
    labels_path  = os.path.join(drug_dir, 'clone_kmeans_id.mat')
    #  only a pre-treatment-baseline condition (day0_frame != 1) has one
    #  of these - day0_frame == 1 means frame 1 IS day 0, so there's no
    #  earlier lineage to map back to, and no such file exists. See
    #  append_labels.py's own docstring for what this is used for.
    lineage_mat_path = (
        os.path.join(drug_dir, f'lineage_frame{day0_frame}_to_frame1.mat') if day0_frame != 1 else None
    )

    # --- step 1: discover and load cell track tables ---
    print("\n[1/7] Discovering and loading track tables...")
    t = time.time()
    track_table_files, segmentation_info_files = discover_tracks(drug_dir)
    df = load_track_table(track_table_files)
    print(f"  Loaded {len(df)} rows across {df['track'].nunique()} tracks ({time.time()-t:.1f}s)")

    # --- step 2: append lineage classification labels ---
    print("\n[2/7] Appending classification labels...")
    t = time.time()
    df = append_labels(df, labels_path, day0_frame, lineage_mat_path=lineage_mat_path)
    print(f"  Done ({time.time()-t:.1f}s)")

    # --- step 3: load nuclear data ---
    print("\n[3/7] Loading nuclear data...")
    t = time.time()
    nuc_df = load_nuclear_data(segmentation_info_files, img_size=config.IMG_SIZE)
    print(f"  Loaded {len(nuc_df)} nuclei ({time.time()-t:.1f}s)")

    # --- step 4: assign pixel IDs ---
    print("\n[4/7] Assigning pixel IDs...")
    t = time.time()
    df = add_pixel_ids(df, seg_mask_dir, buffer=config.BUFFER, n_jobs=config.N_JOBS)
    print(f"  Done ({time.time()-t:.1f}s)")

    # --- step 5: join cell and nuclear data ---
    print("\n[5/7] Joining cell and nuclear data...")
    t = time.time()
    df = join_data(df, nuc_df)
    print(f"  Done ({time.time()-t:.1f}s)")

    # --- step 6: build masks ---
    print("\n[6/7] Building masks...")
    t = time.time()
    df, masks, dtype = build_masks(df, seg_mask_dir, n_jobs=config.N_JOBS)
    print(f"  Done ({time.time()-t:.1f}s)")

    # --- step 7: combine tracks into per-frame TIFFs ---
    print("\n[7/7] Combining tracks...")
    t = time.time()
    combine_tracks(df, masks, drug, config.COMBINED_MASKS_DIR, dtype, img_size=config.IMG_SIZE)
    print(f"  Done ({time.time()-t:.1f}s)")

    # --- save a few failure example crops for visual inspection ---
    failure_examples_dir = os.path.join(config.PROCESSED_DATA_DIR, 'failure_examples', drug)
    save_failure_examples(df, seg_mask_dir, drug, failure_examples_dir)

    # --- export metadata ---
    print("\nExporting metadata...")
    meta_cols = ['frame', 'node_id', 'pred_node_id', 'lin_id', 'pixel_id', 'has_mask', 'pixel_dup', 'mask_fail_reason', 'm_label', 'k_label']
    out_path  = os.path.join(config.PROCESSED_DATA_DIR, f"{drug}_metadata.csv")
    df[meta_cols].to_csv(out_path, index=False)
    print(f"  Saved to {out_path}")

    # --- summary ---
    t_total  = time.time() - t_start
    n_total  = len(df)
    n_valid  = df['has_mask'].sum()
    n_failed = n_total - n_valid
    reasons  = df['mask_fail_reason'].value_counts()

    print(f"\n{'='*50}")
    print(f"Summary: {drug}")
    print(f"  Total cells:          {n_total}")
    print(f"  has_mask=True:        {n_valid} ({100*n_valid/n_total:.1f}%)")
    print(f"  has_mask=False:       {n_failed} ({100*n_failed/n_total:.1f}%)")
    print(f"    no_nuc_match:       {reasons.get('no_nuc_match', 0)} ({100*reasons.get('no_nuc_match', 0)/n_total:.1f}%)")
    print(f"    no_cell_seg:        {reasons.get('no_cell_seg', 0)} ({100*reasons.get('no_cell_seg', 0)/n_total:.1f}%)")
    print(f"    pixel_dup:          {reasons.get('pixel_dup', 0)} ({100*reasons.get('pixel_dup', 0)/n_total:.1f}%)")
    print(f"    multi_nuc:          {reasons.get('multi_nuc', 0)} ({100*reasons.get('multi_nuc', 0)/n_total:.1f}%)")
    print(f"    nuc_outside_cell:   {reasons.get('nuc_outside_cell', 0)} ({100*reasons.get('nuc_outside_cell', 0)/n_total:.1f}%)")
    print(f"    multi_cell:         {reasons.get('multi_cell', 0)} ({100*reasons.get('multi_cell', 0)/n_total:.1f}%)")
    print(f"  Total time:           {t_total:.1f}s")
    print(f"{'='*50}")

    # --- per-frame retention breakdown ---
    # lets you see whether loss is concentrated in particular frames (e.g.
    # later frames getting more crowded) rather than spread evenly, and
    # which specific failure mode drives it in each frame
    print(f"\nPer-frame retention: {drug}")
    header = (
        f"  {'frame':>5} {'total':>7} {'valid':>7} {'valid%':>7} "
        f"{'no_nuc':>7} {'no_seg':>7} {'dup':>6} {'m_nuc':>6} {'nuc_out':>8} {'m_cell':>7}"
    )
    print(header)
    print('  ' + '-' * (len(header) - 2))
    for frame in sorted(df['frame'].unique()):
        frame_df    = df[df['frame'] == frame]
        frame_total = len(frame_df)
        frame_valid = frame_df['has_mask'].sum()
        frame_pct   = 100 * frame_valid / frame_total if frame_total > 0 else 0.0
        frame_reasons = frame_df['mask_fail_reason'].value_counts()
        print(
            f"  {frame:>5} {frame_total:>7} {frame_valid:>7} {frame_pct:>6.1f}% "
            f"{frame_reasons.get('no_nuc_match', 0):>7} {frame_reasons.get('no_cell_seg', 0):>7} "
            f"{frame_reasons.get('pixel_dup', 0):>6} {frame_reasons.get('multi_nuc', 0):>6} "
            f"{frame_reasons.get('nuc_outside_cell', 0):>8} {frame_reasons.get('multi_cell', 0):>7}"
        )


def main():
    os.makedirs(config.COMBINED_MASKS_DIR, exist_ok=True)

    missing_day0 = set(config.DRUG_DIRS) - set(config.DAY0_FRAMES)
    assert not missing_day0, (
        f"config.DAY0_FRAMES is missing entry/entries for: {sorted(missing_day0)} - every drug in "
        f"DRUG_DIRS must specify which frame day 0 (drug addition) falls on, since it controls how "
        f"lineage classification labels get paired with cells (see pipeline/append_labels.py)"
    )

    print(f"Found conditions: {list(config.DRUG_DIRS.keys())}")

    skipped  = []
    succeeded = []
    failed   = []  # list of (drug, exception) tuples

    for drug, drug_dir in config.DRUG_DIRS.items():
        # {drug}_metadata.csv is the last file process_drug() writes, so its
        # presence means that drug's run already finished - skip it rather
        # than redoing the full (slow) pipeline. Delete the CSV to force a
        # drug to be reprocessed (e.g. after changing config.py or raw data).
        out_path = os.path.join(config.PROCESSED_DATA_DIR, f"{drug}_metadata.csv")
        if os.path.exists(out_path):
            print(f"\nSkipping {drug}: {out_path} already exists")
            skipped.append(drug)
            continue

        try:
            process_drug(drug, drug_dir, config.DAY0_FRAMES[drug])
        except Exception as e:
            # Conditions are fully independent (each reads its own drug_dir
            # and writes its own {drug}_metadata.csv / own masks) - a failure
            # processing one (e.g. a corrupt .mat file, a malformed track
            # table, an assertion failure somewhere in the 7-step pipeline)
            # must not prevent every other, likely-fine condition from ever
            # being attempted in this (long-running, SLURM-submitted) job.
            print(f"\n{'!'*50}")
            print(f"!!! FAILED: {drug}")
            print(f"{'!'*50}")
            print(traceback.format_exc())
            print(f"{'!'*50}\n")
            failed.append((drug, e))
            continue
        else:
            succeeded.append(drug)

    # --- final summary ---
    # a long job's tail output needs to show at a glance whether everything
    # actually completed, rather than requiring someone to scroll back
    # through potentially-huge per-condition logs to notice a failure
    # buried in the middle
    print(f"\n{'='*50}")
    print("Final summary")
    print(f"{'='*50}")
    print(f"  Succeeded ({len(succeeded)}): {succeeded}")
    print(f"  Skipped, already done ({len(skipped)}): {skipped}")
    if failed:
        print(f"  FAILED ({len(failed)}):")
        for drug, e in failed:
            print(f"    - {drug}: {e}")
    else:
        print(f"  Failed (0): []")
    print(f"{'='*50}")

    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
