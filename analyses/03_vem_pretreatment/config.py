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

###### These datasets
#  Same question, asked at two different pre-treatment durations:
#  vem_1uM_48hrsbefore (frame 1 is day -2, frame 3 is day 0) and
#  vem_1uM_144hrsbefore (frame 1 is day -6, frame 7 is day 0). Neither
#  dataset's frame-1 cells get a classification from process_imaging_data
#  (classification starts at day 0), so each frame-1 cell instead gets a
#  fate-mixture percentage (see shared/lineage_fate.py) from its day-0
#  descendants. Every available frame-1 cell/nucleus goes through CAJAL -
#  no sampling budget, unlike naive_vs_vem.
FRAMES = [1]

#  day0_frame picks out which lineage_frame{N}_to_frame1.mat file resolves
#  each frame-1 lineage's eventual day-0 descendants (see
#  shared/lineage_fate.py) - everything condition-specific below is
#  derived from drug + day0_frame alone.
#  repeat_drug() is repeat mode's one hook (REPEAT_RUN=1 in the
#  environment - see shared/repeat_mode.py): off by default, so these
#  'drug' values are unchanged unless explicitly opted into. Every path
#  below (raw_drug_dir, lineage_mat_path, clone_kmeans_mat_path,
#  metadata_csv_path) derives from this one field, so repeat mode
#  redirects all of them automatically.
CONDITIONS = {
    '48hr': {
        'drug':       repeat_drug('vem_1uM_48hrsbefore'),
        'day0_frame': 3,
    },
    '144hr': {
        'drug':       repeat_drug('vem_1uM_144hrsbefore'),
        'day0_frame': 7,
    },
}

###### Paths
#  process_imaging_data's output is read directly from its own
#  processed_data/ - no copy step. process_imaging_data/ is part of this
#  same repo, at a fixed location relative to this file (not wherever the
#  repo happens to be checked out), so its root is derived from config.py's
#  own location rather than a hardcoded absolute path.
PROCESS_IMAGING_DATA_ROOT = os.path.join(_REPO_ROOT, 'process_imaging_data')
PROCESSED_DATA_DIR        = os.path.join(PROCESS_IMAGING_DATA_ROOT, 'processed_data')
COMBINED_MASKS_DIR        = os.path.join(PROCESSED_DATA_DIR, 'combined_masks')

#  raw_data/ is gitignored and may live outside the repo checkout
#  entirely, so (unlike PROCESS_IMAGING_DATA_ROOT above) this stays an
#  explicit path - same root process_imaging_data's own config.DRUG_DIRS
#  values live under.
_RAW_DATA_ROOT = '/projects/b1042/GoyalLab/sohini/drug_response_morphology/raw_data'


def raw_drug_dir(condition: str) -> str:
    return os.path.join(_RAW_DATA_ROOT, CONDITIONS[condition]['drug'])


#  lineage_table: file_idx, new_clone_id_global, old_clone_id_frame1 - see
#  shared/lineage_fate.py for exactly how these relate a condition's day-0
#  cells back to its frame-1 lineage.
def lineage_mat_path(condition: str) -> str:
    day0_frame = CONDITIONS[condition]['day0_frame']
    return os.path.join(raw_drug_dir(condition), f'lineage_frame{day0_frame}_to_frame1.mat')


#  cloneClassification - same file process_imaging_data's append_labels.py
#  reads; new_clone_id_global above is the 1-indexed row number into it.
def clone_kmeans_mat_path(condition: str) -> str:
    return os.path.join(raw_drug_dir(condition), 'clone_kmeans_id.mat')


def metadata_csv_path(condition: str) -> str:
    return os.path.join(PROCESSED_DATA_DIR, f"{CONDITIONS[condition]['drug']}_metadata.csv")


###### Classification scheme (from process_imaging_data's cloneClassification)
#  m_label: 1 = dying, 2 = persister, 3 = proliferator - confirmed stable
#  across every experiment. This mapping's biological basis (what the
#  upstream k-means clusters actually represent) isn't derivable from
#  this repo - confirm with whoever set up that clustering if you need
#  to verify it. See shared/classify.py.
#  Used by shared/lineage_fate.py to classify each day-0 cell before
#  rolling its subclass up into each frame-1 lineage's fate-mixture
#  percentages.
DYING_M_LABEL      = 1
PERSISTING_M_LABEL = 2
PROLIF_M_LABEL     = 3

#  Within m_label == 3, k_label splits slow vs fast proliferators - but
#  that k-means clustering is fit INDEPENDENTLY per raw experiment, so
#  which numeric k_label values mean 'slow' vs 'fast' isn't guaranteed
#  stable across the '48hr'/'144hr' conditions - or even across a repeat
#  run of a condition vs. its original run (see shared/repeat_mode.py).
#  The SAME condition (e.g. vem_1uM_144hrsbefore) can also be used by
#  more than one analysis (analyses/06_basic_shape_features also uses
#  it) - rather than each analysis keeping its own independently-
#  editable copy of that condition's scheme (which nothing would keep in
#  sync), this is loaded from process_imaging_data/config.py's own
#  PROLIF_K_LABELS_BY_CONDITION, the one central place every analysis
#  reads it from - see shared/classify.py's load_central_prolif_scheme().
#  NOTE: this dict is keyed by CANONICAL condition name
#  (vem_1uM_48hrsbefore/vem_1uM_144hrsbefore - i.e. CONDITIONS[...]['drug'],
#  not CONDITIONS's own '48hr'/'144hr' keys) - every call site must look
#  up a condition's own 'drug' value, not this analysis's local
#  CONDITIONS key, via shared/classify.py's resolve_prolif_k_labels().
PROLIF_K_LABELS_BY_CONDITION = load_central_prolif_scheme()

#  each condition gets its own output subtree (masks/CAJAL distances can't
#  be mixed across datasets) - output/48hr/..., output/144hr/...
#  repeat_output_dir() redirects this to a sibling 'output_repeat' under
#  repeat mode - since these subtrees are keyed by CONDITION NAME
#  ('48hr'/'144hr'), not by drug name, repeat_drug() above wouldn't by
#  itself change this path at all, so this is the thing that actually
#  keeps a repeat run from overwriting the original's results (see
#  shared/repeat_mode.py's own docstring for why).
OUTPUT_DIR = repeat_output_dir('output')


def output_dir(condition: str) -> str:
    return os.path.join(OUTPUT_DIR, condition)


def masks_dir(condition: str) -> str:
    return os.path.join(output_dir(condition), 'masks')


def cajal_output_dir(condition: str) -> str:
    return os.path.join(output_dir(condition), 'cajal_output')


###### Mask extraction / CAJAL parameters (same for both conditions)
PAD_SIZE   = 200   # pixels of zero-padding added to each side of extracted masks
N_JOBS     = 52    # parallel jobs for mask extraction / CAJAL - must match slurm_submit.sh's --cpus-per-task
N_POINTS   = 75    # points sampled per cell for CAJAL's icdm
N_CLUSTERS = 20    # clusters for quantized GW
