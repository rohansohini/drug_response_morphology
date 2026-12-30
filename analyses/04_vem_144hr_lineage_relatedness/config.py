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

###### These conditions
#  vem_1uM_144hrsbefore (the same dataset 03_vem_pretreatment's '144hr'
#  condition uses): frame 7 is day 0 (drug addition). Frames
#  1-BEFORE_DRUG_END_FRAME are BEFORE the drug was added; frames
#  AFTER_DRUG_START_FRAME-AFTER_DRUG_END_FRAME are AFTER.
#
#  naive (a second, entirely separate condition - never treated with any
#  drug at all): used as a sanity-check control, expected to look like
#  the vem before-drug window since neither has seen a drug yet, sampled
#  over frames 1-BEFORE_DRUG_END_FRAME - the SAME length as the vem
#  before-drug window, for a fair comparison.
#
#  All three - before-drug, after-drug, naive - are now THREE SEPARATE
#  CAJAL runs (own output subtree, own masks, own distance matrix each),
#  not two: before-drug and after-drug used to be pooled into one
#  combined vem run spanning frames 1-AFTER_DRUG_END_FRAME, with the
#  before/after split done only when building sister/cousin pairs in the
#  notebook. Since the sister/cousin test is self-contained per group
#  (each group's real pairs are only ever compared against that SAME
#  group's own null - see 01_relatedness.ipynb's Method), no group ever
#  needed the other's distances anyway, so splitting the combined run in
#  two loses nothing - and the GW distance computation is quadratic in
#  cell count, so two half-sized runs cost roughly HALF what one combined
#  run of the same per-frame sample size did. That saved compute is spent
#  below as a deeper per-frame sample (SAMPLE_SIZE_PER_FRAME) rather than
#  banked, at roughly the same total wall-clock as the old combined run.
#  repeat_drug() is repeat mode's one hook (REPEAT_RUN=1 in the
#  environment - see shared/repeat_mode.py): off by default, so DRUG and
#  NAIVE_DRUG below are unchanged unless explicitly opted into. Both
#  CONDITIONS and TREE_DATASETS derive their own 'drug' fields from
#  these two, so repeat mode redirects every one of them automatically.
DRUG       = repeat_drug('vem_1uM_144hrsbefore')
NAIVE_DRUG = repeat_drug('naive')

AFTER_DRUG_START_FRAME = 7    # day 0 - fixed by the data, not tunable
BEFORE_DRUG_END_FRAME   = 5    # before-drug range: frames 1-BEFORE_DRUG_END_FRAME (also naive's own comparison window length)
AFTER_DRUG_END_FRAME    = 11   # after-drug range: frames AFTER_DRUG_START_FRAME-AFTER_DRUG_END_FRAME
#  frame 6 (day -1, the frame immediately before day 0) is missing
#  entirely from the vem dataset's raw data as of writing - it falls
#  outside BOTH ranges above (frames 1-5 and 7-11), so it's simply never
#  selected at all, deliberately. select_cells.py and the notebook also
#  both skip any OTHER empty frame gracefully, rather than assuming
#  every configured frame has cells - useful if a frame somewhere in
#  7-11 also turns out to be missing.

#  each CAJAL run's own drug name (for metadata_csv_path()/extract_masks)
#  and its own (min_frame, max_frame) sampling window, inclusive.
#
#  'tree' names which of the two LINEAGE TREES (see TREE_DATASETS below)
#  this run's sister/cousin pairs should be looked up in. before-drug and
#  after-drug are two frame-windows of the exact same tracked lineages
#  (same underlying movie/metadata, same divisions), so even though
#  they're now two separate CAJAL runs, they still share ONE lineage
#  tree - built from vem's FULL metadata, not just one window's worth,
#  so that an ancestor chain reaching back before a window's own
#  min_frame is never cut off (see TREE_DATASETS). naive has its own,
#  wholly separate tree.
CONDITIONS = {
    'before-drug': {'drug': DRUG,       'min_frame': 1,                      'max_frame': BEFORE_DRUG_END_FRAME, 'tree': 'vem'},
    'after-drug':  {'drug': DRUG,       'min_frame': AFTER_DRUG_START_FRAME, 'max_frame': AFTER_DRUG_END_FRAME,  'tree': 'vem'},
    'naive':       {'drug': NAIVE_DRUG, 'min_frame': 1,                      'max_frame': BEFORE_DRUG_END_FRAME, 'tree': 'naive'},
}

#  each lineage TREE's own full metadata/span, read once and shared by
#  every CONDITIONS entry with a matching 'tree' (vem's tree is shared by
#  both before-drug and after-drug above). 'max_frame' here is the
#  tree's own full span, not any one run's narrower sampling window.
TREE_DATASETS = {
    'vem':   {'drug': DRUG,       'max_frame': AFTER_DRUG_END_FRAME},
    'naive': {'drug': NAIVE_DRUG, 'max_frame': BEFORE_DRUG_END_FRAME},
}

###### Sampling
#  No subclass stratification here - this analysis never classifies
#  cells by subclass at all (see root README's "Classification scheme",
#  not used here), so a flat per-frame sample size is enough; no budget
#  split/water-filling needed (c.f. naive_vs_vem/vem_full_timecourse).
#  A simple, lineage-UNaware subsample - which real sister/cousin pairs
#  survive (both members independently selected) is left to chance, not
#  biased towards keeping more of them. Same sample size for every
#  condition.
SAMPLE_SIZE_PER_FRAME = 1500
SAMPLE_SEED = 42

###### Paths
#  process_imaging_data's output is read directly from its own
#  processed_data/ - no copy step. process_imaging_data/ is part of this
#  same repo, at a fixed location relative to this file (not wherever the
#  repo happens to be checked out), so its root is derived from config.py's
#  own location rather than a hardcoded absolute path.
PROCESS_IMAGING_DATA_ROOT = os.path.join(_REPO_ROOT, 'process_imaging_data')
PROCESSED_DATA_DIR        = os.path.join(PROCESS_IMAGING_DATA_ROOT, 'processed_data')
COMBINED_MASKS_DIR        = os.path.join(PROCESSED_DATA_DIR, 'combined_masks')


def metadata_csv_path(drug: str) -> str:
    return os.path.join(PROCESSED_DATA_DIR, f'{drug}_metadata.csv')


#  each condition gets its own output subtree (masks/CAJAL distances
#  can't be mixed across datasets or across frame windows) -
#  output/before-drug/..., output/after-drug/..., output/naive/...
#  repeat_output_dir() redirects this to a sibling 'output_repeat' under
#  repeat mode - since these subtrees are keyed by CONDITION NAME, not
#  by drug name, repeat_drug() above wouldn't by itself change this
#  path at all, so this is the thing that actually keeps a repeat run
#  from overwriting the original's results.
OUTPUT_DIR = repeat_output_dir('output')


def output_dir(condition: str) -> str:
    return os.path.join(OUTPUT_DIR, condition)


def masks_dir(condition: str) -> str:
    return os.path.join(output_dir(condition), 'masks')


def cajal_output_dir(condition: str) -> str:
    return os.path.join(output_dir(condition), 'cajal_output')


###### Mask extraction / CAJAL parameters (same for every condition)
PAD_SIZE   = 200   # pixels of zero-padding added to each side of extracted masks
N_JOBS     = 52    # parallel jobs for mask extraction / CAJAL - must match slurm_submit.sh's --cpus-per-task
N_POINTS   = 75    # points sampled per cell for CAJAL's icdm
N_CLUSTERS = 20    # clusters for quantized GW

###### Pair-similarity test parameters (shared/pair_similarity.py)
#  No UMAP/PHATE here, same as vem_48hr/144hr_pretreatment: the question
#  below needs the real CAJAL distances directly, not a 2D projection.
#  The null is now FRAME-MATCHED and scales with how many real pairs
#  there are (N_NULL_PER_PAIR drawn per real pair, not one fixed total
#  pool) - see shared/pair_similarity.py's pair_distance_permutation_test.
N_NULL_PER_PAIR = 100     # frame-matched random pairs drawn per real pair
TEST_SEED       = 42

#  shared/pair_similarity.py's bootstrap_cluster_effect_size - resamples
#  whole lineage trees (by lin_id) for a confidence interval that
#  properly accounts for pairs sharing ancestry within one tree.
N_BOOTSTRAP      = 2000
BOOTSTRAP_SEED   = 123   # different from TEST_SEED so bootstrap resampling noise isn't correlated with the main test's own null draw

###### Relatedness-by-degree parameters (notebooks/01_relatedness.ipynb's
#  degree-by-degree decay curve, alongside - not replacing - the
#  sisters/cousins bar chart above). Generalizes this notebook's own
#  sister (degree 1) / cousin (degree 2) test to arbitrary generational
#  distance via shared.lineage_tree.find_relative_pairs, the exact same
#  generalization analyses/06_basic_shape_features's own
#  notebooks/02_relatedness_by_degree.ipynb already made for basic shape
#  features instead of CAJAL distances - see that analysis's own
#  config.py for the precedent these two constants follow.
#
#  Sisters (1) through third cousins (4), same upper bound as analysis
#  06 - but here that depth is far less likely to be reached: each
#  group's own CAJAL-sampled window spans only ~5 frames
#  (BEFORE_DRUG_END_FRAME/AFTER_DRUG_END_FRAME above), not analysis 06's
#  entire available timecourse, and a degree-3/4 relationship needs
#  several sequential divisions within that window on BOTH branches. A
#  group with too few surviving pairs at a given degree is skipped
#  there (MIN_PAIRS_PER_DEGREE below), not forced - so leaving the upper
#  bound at 4 costs nothing beyond a probably-empty degree 3/4 for some
#  or all of the three groups, which is itself a real, honest finding
#  about this dataset's generational depth, not a bug to work around.
DEGREES = [1, 2, 3, 4]

#  Same purpose, and the same value, as analysis 06's own
#  MIN_PAIRS_PER_DEGREE (see that analysis's config.py for the full
#  argument: bootstrap_fold_change resamples at the whole-lineage-TREE
#  level, so a handful of surviving pairs can mean just one or two
#  independent trees behind the entire bootstrap CI - too few to trust).
#  Kept at the SAME 20, not lowered to match this analysis's smaller,
#  deliberately-sampled population (SAMPLE_SIZE_PER_FRAME = 1500 per
#  frame, over a ~5-frame window, vs. analysis 06's full, unsampled
#  population over its entire timecourse): the reliability argument
#  behind this floor is about how many INDEPENDENT TREES a degree's
#  surviving pairs are drawn from, not about how large the population
#  feeding into that degree happens to be, so a smaller population isn't
#  itself a reason to accept a less reliable CI. Degrees 1 and 2 already
#  clear this comfortably here (the existing sister/cousin bar chart
#  above has never needed to skip either one); degree 3/4 are the ones
#  most likely to fall short, in which case they're plotted as a gap
#  (see shared.pair_similarity.plot_fold_change_by_degree) rather than
#  reported from too few trees.
MIN_PAIRS_PER_DEGREE = 20

#  No MAX_PAIRS_PER_COMBINATION-style cap here (c.f. analysis 06's own
#  config.py): that cap exists there because a full-timecourse,
#  full-population run can surface tens of thousands of canonical pairs
#  at degree=1 alone, and bootstrap_fold_change redraws a null for ALL
#  of them on every one of N_BOOTSTRAP resamples. This analysis's own
#  population is deliberately far smaller at every step that matters
#  for a pair to survive: at most SAMPLE_SIZE_PER_FRAME=1500 CAJAL-
#  embedded cells per frame, over only ~5 frames per group (~7500 cells
#  per group at most, not analysis 06's hundreds of thousands across its
#  full timecourse), and a true pair only survives as a CANONICAL pair
#  at all if BOTH sides independently landed in that lineage-unaware
#  subsample (select_cells.py) - which shrinks the realized pair count
#  quadratically in the sampling fraction, on top of the population
#  itself already being much smaller. The sister/cousin counts this
#  notebook already prints (before this change) are the empirical check
#  on this reasoning every real run performs for free: if a future run
#  of this analysis (e.g. a much larger SAMPLE_SIZE_PER_FRAME, or a
#  wider frame window) ever prints a degree=1 count in the thousands,
#  that's the signal to add a cap here the same way analysis 06 did, not
#  something to guess at in advance.

