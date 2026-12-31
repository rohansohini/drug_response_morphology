import os
import sys

#  repo root (where shared/ lives) is two levels up from this analysis's
#  own directory - same re-anchoring boilerplate as every other
#  analysis's own config.py.
_THIS_DIR  = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, '..', '..'))
sys.path.insert(0, _REPO_ROOT)
from shared.classify import load_central_prolif_scheme

###### This analysis reads analysis 06's own outputs directly - it never
#  re-extracts anything itself (no mask reading, no regionprops_table
#  call). See analyses/06_basic_shape_features/config.py for where
#  {condition}_shape_features.csv and {drug}_metadata.csv actually come
#  from.
ANALYSIS_06_DIR    = os.path.join(_REPO_ROOT, 'analyses', '06_basic_shape_features')
PROCESSED_DATA_DIR = os.path.join(_REPO_ROOT, 'process_imaging_data', 'processed_data')

###### Four RUNS, not analysis 06's own REPEAT_RUN=1 env toggle
#  The whole point of this analysis is a direct, side-by-side
#  reproducibility check (naive vs. naive_repeat, vem_1uM vs.
#  vem_1uM_repeat) - so it needs BOTH an original run's and its
#  repeat's data loaded in the SAME process at once. shared/repeat_mode.py's
#  REPEAT_RUN=1 toggle can't hold two states in one process (every
#  analysis's own config.py, analysis 06's included, bakes repeat-or-not
#  into its own OUTPUT_DIR/drug names once, at import time) - so rather
#  than requiring the user to re-run analysis 06 twice (REPEAT_RUN unset,
#  then =1) and diff two separate output trees by hand, this config.py
#  constructs both sets of paths directly, by hand, as a deliberate,
#  documented departure from the rest of this repo's "an analysis never
#  knows repeat mode exists" convention.
#
#  Each entry:
#    name:         this run's own display label (x-axis/legend tag)
#    output_root:  'output' (original) or 'output_repeat' (repeat) -
#                  analysis 06's own OUTPUT_DIR under REPEAT_RUN=1 (see
#                  shared.repeat_mode.repeat_output_dir)
#    condition:    analysis 06's own CONDITIONS key - this is what its
#                  output_dir()/shape_features_csv_path() are keyed by,
#                  and it is the SAME for a run and its repeat (e.g.
#                  'naive' for both 'naive' and 'naive_repeat') since
#                  repeat_output_dir() redirects the OUTPUT ROOT, not the
#                  per-condition subdirectory name - only
#                  repeat_drug(), applied to the DRUG below, carries the
#                  '_repeat' suffix
#    drug:         the actual drug name analysis 06 extracted this run's
#                  shape features under (repeat_drug(condition) when
#                  REPEAT_RUN=1 was set for that extraction run) - this
#                  is the name process_imaging_data's own
#                  {drug}_metadata.csv is written under, and the key
#                  process_imaging_data/config.py's own
#                  PROLIF_K_LABELS_BY_CONDITION is indexed by
RUNS = [
    {'name': 'naive',         'output_root': 'output',        'condition': 'naive',   'drug': 'naive'},
    {'name': 'naive_repeat',  'output_root': 'output_repeat', 'condition': 'naive',   'drug': 'naive_repeat'},
    {'name': 'vem_1uM',        'output_root': 'output',        'condition': 'vem_1uM', 'drug': 'vem_1uM'},
    {'name': 'vem_1uM_repeat', 'output_root': 'output_repeat', 'condition': 'vem_1uM', 'drug': 'vem_1uM_repeat'},
]
RUN_NAMES = [run['name'] for run in RUNS]

#  the two drug-effect comparisons this analysis exists to run side by
#  side: does vemurafenib change this feature (naive vs. vem_1uM), and
#  does that same effect show up again in the independent repeat
#  experiment (naive_repeat vs. vem_1uM_repeat)?
COMPARISONS = [
    ('naive', 'vem_1uM'),
    ('naive_repeat', 'vem_1uM_repeat'),
]


def shape_features_csv_path(run: dict) -> str:
    '''
    Mirrors analysis 06's own shape_features_csv_path(condition), but
    rooted at whichever of its two output trees (output/ or
    output_repeat/) this run's own data was written under - see RUNS's
    own comment for why that's not always analysis 06's own
    config.OUTPUT_DIR (this process never sets REPEAT_RUN itself).
    '''
    return os.path.join(ANALYSIS_06_DIR, run['output_root'], run['condition'],
                         f"{run['condition']}_shape_features.csv")


def metadata_csv_path(run: dict) -> str:
    return os.path.join(PROCESSED_DATA_DIR, f"{run['drug']}_metadata.csv")


###### Classification scheme (from process_imaging_data's cloneClassification)
#  m_label: 1 = dying, 2 = persister, 3 = proliferator - same scheme as
#  analysis 06's own config.py (confirmed stable across every
#  experiment - see shared/classify.py).
DYING_M_LABEL      = 1
PERSISTING_M_LABEL = 2
PROLIF_M_LABEL      = 3

#  Within m_label == 3, k_label's slow/fast split is fit INDEPENDENTLY
#  per raw experiment, INCLUDING independently per repeat run (see
#  process_imaging_data/config.py's own PROLIF_K_LABELS_BY_CONDITION
#  comment) - loaded from that one central source of truth, keyed by
#  DRUG name (each RUNS entry's own 'drug', not 'condition' - 'naive'
#  and 'naive_repeat' can have, and here do, different schemes).
PROLIF_K_LABELS_BY_CONDITION = load_central_prolif_scheme()

###### Features / modalities / fate classes
FEATURES   = ['area', 'eccentricity', 'solidity']
MODALITIES = ['nuc', 'cell']
FATE_ORDER = ['dying', 'persisting', 'slow_prolif', 'fast_prolif']

###### Multiple-comparisons correction
#  4 fate classes x 3 features x 2 modalities x 2 comparisons
#  (naive-vs-vem_1uM, naive_repeat-vs-vem_1uM_repeat) = 48 independent
#  Welch t-tests run by this analysis in one pass - see shared_logic.py's
#  own comment (right above where BH-FDR is applied) for why that count
#  specifically gets a Benjamini-Hochberg correction rather than being
#  left as 48 uncorrected raw p-values.
FDR_ALPHA = 0.05

###### Output
OUTPUT_DIR = os.path.join(_THIS_DIR, 'output')
PLOTS_DIR  = os.path.join(OUTPUT_DIR, 'plots')
