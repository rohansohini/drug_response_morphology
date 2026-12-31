import os
import sys

#  repo root (where shared/ lives) is two levels up from this analysis's
#  own directory - needed here (not just by main.py/notebooks) so
#  `from shared.repeat_mode import ...` below resolves regardless of
#  whatever the importing caller already put on sys.path.
_THIS_DIR  = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, '..', '..'))
sys.path.insert(0, _REPO_ROOT)
from shared.repeat_mode import repeat_drug, repeat_output_dir
from shared.classify import load_central_prolif_scheme

###### Drug conditions
#  Must exactly match process_imaging_data's own condition naming (it
#  determines both the {condition}_metadata.csv filenames and the
#  combined mask TIFF filenames) - confirmed against the real files:
#  naive_metadata.csv, vem_1uM_metadata.csv.
#
#  repeat_drug() is repeat mode's one hook (REPEAT_RUN=1 in the
#  environment - see shared/repeat_mode.py): off by default, so these
#  are just 'naive'/'vem_1uM' unless explicitly opted into.
NAIVE_CONDITION = repeat_drug('naive')
VEM_CONDITION   = repeat_drug('vem_1uM')
CONDITIONS      = [NAIVE_CONDITION, VEM_CONDITION]

###### Sampling
#  Total cells selected for CAJAL, split across conditions by weight, then
#  water-filled within each condition across its own (frame, subclass)
#  buckets - see shared/allocation.py and select_cells.py.
TOTAL_CELL_BUDGET = 30_000
CONDITION_WEIGHTS = {NAIVE_CONDITION: 0.2, VEM_CONDITION: 0.8}   # must sum to 1.0

#  process_imaging_data itself no longer caps frames (see its own
#  config.py) - this analysis caps its own frame range explicitly
#  instead, so it keeps comparing naive and vem over the same 1-13
#  window it always has, rather than silently absorbing whatever
#  additional frames show up in {drug}_metadata.csv next.
MAX_FRAME = 13

###### Classification scheme (from process_imaging_data's cloneClassification)
#  m_label: 1 = dying, 2 = persister, 3 = proliferator - confirmed stable
#  across every experiment. This mapping's biological basis (what the
#  upstream k-means clusters actually represent) isn't derivable from
#  this repo - confirm with whoever set up that clustering if you need
#  to verify it. See shared/classify.py.
DYING_M_LABEL      = 1
PERSISTING_M_LABEL = 2
PROLIF_M_LABEL     = 3

#  Within m_label == 3, k_label splits slow vs fast proliferators - but
#  that k-means clustering is fit INDEPENDENTLY per raw experiment, so
#  which numeric k_label values mean 'slow' vs 'fast' isn't guaranteed
#  stable across conditions, or even across a repeat run of a condition
#  vs. its original run (see shared/repeat_mode.py). The SAME condition
#  (e.g. vem_1uM) can also be used by more than one analysis
#  (analyses/05_vem_full_timecourse also uses it) - rather than each
#  analysis keeping its own independently-editable copy of that
#  condition's scheme (which nothing would keep in sync), this is loaded
#  from process_imaging_data/config.py's own PROLIF_K_LABELS_BY_CONDITION,
#  the one central place every analysis reads it from - see
#  shared/classify.py's load_central_prolif_scheme()/
#  resolve_prolif_k_labels().
PROLIF_K_LABELS_BY_CONDITION = load_central_prolif_scheme()

###### Paths
#  process_imaging_data's output is read directly from its own
#  processed_data/ - no copy step. process_imaging_data/ is part of this
#  same repo, at a fixed location relative to this file (not wherever the
#  repo happens to be checked out), so its root is derived from config.py's
#  own location rather than a hardcoded absolute path.
PROCESS_IMAGING_DATA_ROOT = os.path.join(_REPO_ROOT, 'process_imaging_data')
PROCESSED_DATA_DIR        = os.path.join(PROCESS_IMAGING_DATA_ROOT, 'processed_data')
COMBINED_MASKS_DIR        = os.path.join(PROCESSED_DATA_DIR, 'combined_masks')

#  repeat_output_dir() redirects this to a sibling 'output_repeat' under
#  repeat mode - this is what actually keeps a repeat run from
#  overwriting the original's results, not repeat_drug() above (see
#  shared/repeat_mode.py's own docstring for why).
OUTPUT_DIR       = repeat_output_dir('output')
MASKS_DIR        = os.path.join(OUTPUT_DIR, 'masks')
CAJAL_OUTPUT_DIR = os.path.join(OUTPUT_DIR, 'cajal_output')


def metadata_csv_path(condition: str) -> str:
    return os.path.join(PROCESSED_DATA_DIR, f'{condition}_metadata.csv')


###### Mask extraction / CAJAL parameters
PAD_SIZE   = 200   # pixels of zero-padding added to each side of extracted masks
N_JOBS     = 64    # parallel jobs for mask extraction / CAJAL - must match slurm_submit.sh's --cpus-per-task
N_POINTS   = 75    # points sampled per cell for CAJAL's icdm
N_CLUSTERS = 20    # clusters for quantized GW

###### Embedding parameters
#  Both fit directly on the CAJAL GW distance matrix (precomputed).
UMAP_SEED  = 42
PHATE_SEED = 42
