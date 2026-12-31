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

###### This dataset
#  vem_1uM only - frame 1 only. Unlike vem_1uM_48hrsbefore/144hrsbefore
#  (analyses/03_vem_pretreatment), vem_1uM's own day0_frame is 1 (see
#  process_imaging_data/config.py's DAY0_FRAMES) - frame 1 IS day 0 for
#  this condition, so process_imaging_data's cloneClassification has
#  already run on it: every frame-1 ("founder") cell has a real,
#  resolved m_label/k_label and so a single hard subclass
#  (dying/persisting/slow_prolif/fast_prolif) via shared/classify.py's
#  classify_subclass() - no fate-MIXTURE resolution needed here (unlike
#  vem_1uM_48hrsbefore/144hrsbefore, whose frame 1 predates day 0 and so
#  has no classification yet - see shared/lineage_fate.py).
#
#  repeat_drug() is repeat mode's one hook (REPEAT_RUN=1 in the
#  environment - see shared/repeat_mode.py): off by default, so this is
#  just 'vem_1uM' unless explicitly opted into.
CONDITION = repeat_drug('vem_1uM')
FRAMES    = [1]   # "founder" = a vem_1uM cell tracked at frame 1

###### Classification scheme (from process_imaging_data's cloneClassification)
#  m_label: 1 = dying, 2 = persister, 3 = proliferator - confirmed stable
#  across every experiment. See the root README's "Classification scheme"
#  section.
DYING_M_LABEL      = 1
PERSISTING_M_LABEL = 2
PROLIF_M_LABEL     = 3

#  Within m_label == 3, k_label splits slow vs fast proliferators - that
#  k-means clustering is fit INDEPENDENTLY per raw experiment, so which
#  numeric k_label values mean 'slow' vs 'fast' isn't guaranteed stable
#  across conditions, or even across a repeat run of a condition vs. its
#  original run (see shared/repeat_mode.py). The SAME condition (vem_1uM)
#  is also used by analyses/01_naive_vs_vem and analyses/05_vem_full_timecourse
#  - rather than each analysis keeping its own independently-editable
#  copy of that condition's scheme (which nothing would keep in sync),
#  this is loaded from process_imaging_data/config.py's own
#  PROLIF_K_LABELS_BY_CONDITION, the one central place every analysis
#  reads it from - see shared/classify.py's load_central_prolif_scheme().
#  NOTE: this dict is keyed by CANONICAL condition name (config.CONDITION,
#  i.e. already repeat_drug()-resolved) - resolve_prolif_k_labels() in
#  select_cells.py looks it up by that same name.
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


def metadata_csv_path() -> str:
    return os.path.join(PROCESSED_DATA_DIR, f'{CONDITION}_metadata.csv')


#  repeat_output_dir() redirects this to a sibling 'output_repeat' under
#  repeat mode - this is what actually keeps a repeat run from
#  overwriting the original's results, not repeat_drug() above (see
#  shared/repeat_mode.py's own docstring for why).
OUTPUT_DIR       = repeat_output_dir('output')
MASKS_DIR        = os.path.join(OUTPUT_DIR, 'masks')
CAJAL_OUTPUT_DIR = os.path.join(OUTPUT_DIR, 'cajal_output')

###### Mask extraction / CAJAL parameters
#  No sampling budget - every has_mask=True frame-1 (founder) cell goes
#  through CAJAL (see select_cells.py), same precedent as
#  analyses/03_vem_pretreatment's own single-frame, full-population run:
#  one frame has far fewer cells than a multi-frame combined run (e.g.
#  analyses/01_naive_vs_vem's MAX_FRAME=13 window), so no per-frame
#  sampling budget is needed to keep this affordable.
PAD_SIZE   = 200   # pixels of zero-padding added to each side of extracted masks
N_JOBS     = 52    # parallel jobs for mask extraction / CAJAL - must match slurm_submit.sh's --cpus-per-task
N_POINTS   = 75    # points sampled per cell for CAJAL's icdm
N_CLUSTERS = 20    # clusters for quantized GW

###### Embedding parameters
#  Only UMAP is fit here (unlike analyses/01_naive_vs_vem, which also
#  fits PHATE) - the only use of an embedding in this analysis is
#  notebooks/01_fate_heatmap.ipynb's 2D fate heatmap; the quantitative
#  nearest-neighbor fate-consistency test
#  (notebooks/02_nn_fate_consistency_permutation_test.ipynb) runs
#  directly on the CAJAL GW distance matrix itself, never on a
#  projection (see shared/morphology_predicts_fate.py's own docstring
#  for why: UMAP distorts distances).
UMAP_SEED = 42

###### Nearest-neighbor fate-consistency permutation test parameters
#  k=10 matches analyses/03_vem_pretreatment's own equivalent
#  knn_prediction_permutation_test call (notebooks/01_morphology_predicts_fate.ipynb)
#  - no principled reason to pick a different k here, and keeping it
#  identical makes the two analyses' results directly comparable at a
#  glance. N_PERMUTATIONS=10,000 is also that notebook's own value - high
#  enough to resolve a small p-value precisely (the smallest
#  representable p-value is 1/(N_PERMUTATIONS+1)).
K_NEIGHBORS    = 10
N_PERMUTATIONS = 10_000
PERMUTATION_SEED = 42

###### Fate heatmap parameters (notebooks/01_fate_heatmap.ipynb)
#  Number of bins per axis for the 2D-binned fate heatmap (shared/fate_heatmap.py)
#  - same bin count on both axes, applied to whichever embedding's own
#  dim_0/dim_1 range a notebook call passes in.
HEATMAP_BINS = 20
#  A bin showing fewer than this many founders is masked out (NaN/None)
#  in every heatmap panel, rather than showing a 0%/100% fraction or a
#  "dominant" fate computed from just one or two cells - same
#  min-group-size-style reasoning as shared/density_plots.py's own
#  min_group_size/min_total_weight parameters (a estimate from almost no
#  data is noise, not signal).
HEATMAP_MIN_COUNT = 5
