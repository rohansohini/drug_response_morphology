'''
End-to-end dry run of this analysis's main.py pipeline, on tiny synthetic
data - no real raw data, no real CAJAL/UMAP computation (both are heavy,
real-conda-environment-only dependencies - like every other CAJAL-based
analysis's own test suite, e.g. tests/process_imaging_data/test_main.py's
mocked process_drug, the CAJAL/UMAP steps themselves are monkeypatched
out here, and only the orchestration + real steps that have no such
dependency (cell selection, mask extraction, file layout) are actually
exercised against real synthetic inputs).

Run directly: python3 tests/analyses/08_vem_founder_cajal_fate/test_main.py
'''
import contextlib
import io
import os
import shutil
import sys
import tempfile
import types
from unittest.mock import patch

import numpy as np
import pandas as pd
import tifffile

REPO_ROOT    = os.path.join(os.path.dirname(__file__), '..', '..', '..')
ANALYSIS_DIR = os.path.join(REPO_ROOT, 'analyses', '08_vem_founder_cajal_fate')
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, ANALYSIS_DIR)

# cajal itself needs a full conda environment and won't install in a bare
# sandbox - stub it out so shared/cajal/run_cajal.py's top-level `from
# cajal import sample_seg` / `from cajal.qgw import
# quantized_gw_parallel` succeed on import. main.run_cajal itself is
# monkeypatched per-test below anyway (see _fake_run_cajal), so these
# stubs only need to satisfy the import, never actually run.
_fake_cajal = types.ModuleType('cajal')
_fake_cajal.sample_seg = types.ModuleType('cajal.sample_seg')
_fake_cajal.qgw = types.ModuleType('cajal.qgw')
_fake_cajal.qgw.quantized_gw_parallel = lambda **kwargs: None
_fake_cajal.utilities = types.ModuleType('cajal.utilities')
sys.modules['cajal'] = _fake_cajal
sys.modules['cajal.sample_seg'] = _fake_cajal.sample_seg
sys.modules['cajal.qgw'] = _fake_cajal.qgw
sys.modules['cajal.utilities'] = _fake_cajal.utilities

import config
import main


def _write_combined_tiff(path, cell_mask, nuc_mask):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tifffile.imwrite(path, np.stack([cell_mask, nuc_mask]).astype(np.uint16))


def _fake_run_cajal(infolder, out_dir, mask_type, n_points, n_jobs, n_clusters):
    '''Stands in for the real (cajal-conda-env-only) run_cajal - just drops a placeholder dist CSV at the expected path.'''
    dist_csv = os.path.join(out_dir, f"{mask_type}_qgw_{n_points:03d}P_dists.csv")
    with open(dist_csv, 'w') as f:
        f.write('placeholder\n')


def _fake_get_umap_embedding(dist_csv, out_path, seed=42):
    '''Stands in for the real (cajal/umap-conda-env-only) get_umap_embedding - writes a tiny, valid-shaped .npz.'''
    labels = np.array(['fake_label_1', 'fake_label_2'])
    embedding = np.array([[0.0, 0.0], [1.0, 1.0]])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path, labels=labels, embedding=embedding)
    return list(labels), embedding


@contextlib.contextmanager
def _sandboxed_config(tmp_dir):
    '''
    Point config.* at throwaway temp paths for the duration of the `with`
    block, restoring the originals afterwards - mirrors
    tests/process_imaging_data/test_main.py's own _sandboxed_config, so
    this test never touches real processed_data or writes into the real
    analysis output/ directory.
    '''
    combined_masks_dir = os.path.join(tmp_dir, 'combined_masks')
    processed_data_dir = os.path.join(tmp_dir, 'processed_data')
    output_dir          = os.path.join(tmp_dir, 'output')
    os.makedirs(combined_masks_dir, exist_ok=True)
    os.makedirs(processed_data_dir, exist_ok=True)

    orig = {
        'COMBINED_MASKS_DIR': config.COMBINED_MASKS_DIR,
        'PROCESSED_DATA_DIR': config.PROCESSED_DATA_DIR,
        'OUTPUT_DIR':         config.OUTPUT_DIR,
        'MASKS_DIR':          config.MASKS_DIR,
        'CAJAL_OUTPUT_DIR':   config.CAJAL_OUTPUT_DIR,
        'N_JOBS':             config.N_JOBS,
    }
    try:
        config.COMBINED_MASKS_DIR = combined_masks_dir
        config.PROCESSED_DATA_DIR = processed_data_dir
        config.OUTPUT_DIR         = output_dir
        config.MASKS_DIR          = os.path.join(output_dir, 'masks')
        config.CAJAL_OUTPUT_DIR   = os.path.join(output_dir, 'cajal_output')
        config.N_JOBS              = 1
        # main.py re-anchors these three to its own ANALYSIS_DIR on import,
        # which already happened before this context manager runs - so
        # re-anchor main's OWN copies too, to the same throwaway paths
        main.config.OUTPUT_DIR       = output_dir
        main.config.MASKS_DIR        = config.MASKS_DIR
        main.config.CAJAL_OUTPUT_DIR = config.CAJAL_OUTPUT_DIR
        yield combined_masks_dir, processed_data_dir
    finally:
        for key, value in orig.items():
            setattr(config, key, value)


def test_main_runs_end_to_end_on_synthetic_founders():
    tmp_dir = tempfile.mkdtemp()
    try:
        with _sandboxed_config(tmp_dir) as (combined_masks_dir, processed_data_dir):
            # --- synthetic combined mask TIFF: 4 founders at frame 1 ---
            cell_mask = np.array([[1, 2], [3, 4]])
            nuc_mask  = np.array([[1, 2], [3, 4]])
            _write_combined_tiff(
                os.path.join(combined_masks_dir, f'{config.CONDITION}_frame_01_mask.tiff'),
                cell_mask, nuc_mask,
            )

            # --- synthetic metadata: one founder per subclass, all has_mask=True ---
            slow_k = config.PROLIF_K_LABELS_BY_CONDITION[config.CONDITION]['slow'][0]
            fast_k = config.PROLIF_K_LABELS_BY_CONDITION[config.CONDITION]['fast'][0]
            metadata = pd.DataFrame([
                {'frame': 1, 'pixel_id': 1, 'm_label': config.DYING_M_LABEL,      'k_label': slow_k, 'has_mask': True},
                {'frame': 1, 'pixel_id': 2, 'm_label': config.PERSISTING_M_LABEL, 'k_label': slow_k, 'has_mask': True},
                {'frame': 1, 'pixel_id': 3, 'm_label': config.PROLIF_M_LABEL,     'k_label': slow_k, 'has_mask': True},
                {'frame': 1, 'pixel_id': 4, 'm_label': config.PROLIF_M_LABEL,     'k_label': fast_k, 'has_mask': True},
            ])
            metadata.to_csv(config.metadata_csv_path(), index=False)

            captured = io.StringIO()
            with patch('main.run_cajal', side_effect=_fake_run_cajal), \
                 patch('main.get_umap_embedding', side_effect=_fake_get_umap_embedding), \
                 contextlib.redirect_stdout(captured):
                main.main()

            # --- step 1: selection was saved, with every founder and correct subclasses ---
            selected_path = os.path.join(config.CAJAL_OUTPUT_DIR, 'selected_metadata.csv')
            assert os.path.exists(selected_path)
            selected = pd.read_csv(selected_path)
            assert len(selected) == 4
            assert set(selected['subclass']) == {'dying', 'persisting', 'slow_prolif', 'fast_prolif'}

            # --- step 2: masks were really extracted (extract_masks is NOT mocked) ---
            cell_mask_path = os.path.join(config.MASKS_DIR, 'cell', f'{config.CONDITION}_frame_01_cell_mask_sampled.tiff')
            nuc_mask_path  = os.path.join(config.MASKS_DIR, 'nuc',  f'{config.CONDITION}_frame_01_nuc_mask_sampled.tiff')
            assert os.path.exists(cell_mask_path)
            assert os.path.exists(nuc_mask_path)
            extracted = tifffile.imread(cell_mask_path)
            assert set(np.unique(extracted).tolist()) == {0, 1, 2, 3, 4}, "every one of the 4 founders should survive extraction (no sampling budget)"

            # --- step 3: CAJAL was invoked once per modality ---
            assert os.path.exists(os.path.join(config.CAJAL_OUTPUT_DIR, f'cell_qgw_{config.N_POINTS:03d}P_dists.csv'))
            assert os.path.exists(os.path.join(config.CAJAL_OUTPUT_DIR, f'nuc_qgw_{config.N_POINTS:03d}P_dists.csv'))

            # --- step 4: UMAP embedding was fit (faked) for both modalities ---
            assert os.path.exists(os.path.join(config.CAJAL_OUTPUT_DIR, 'cell_umap.npz'))
            assert os.path.exists(os.path.join(config.CAJAL_OUTPUT_DIR, 'nuc_umap.npz'))
            # PHATE is deliberately NOT fit in this analysis (see config.py's own comment)
            assert not os.path.exists(os.path.join(config.CAJAL_OUTPUT_DIR, 'cell_phate.npz'))

            print("PASS: main() runs end-to-end on synthetic founders (selection -> mask extraction -> "
                  "CAJAL -> UMAP, with CAJAL/UMAP themselves mocked out)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == '__main__':
    test_main_runs_end_to_end_on_synthetic_founders()
    print("\nAll tests passed.")
