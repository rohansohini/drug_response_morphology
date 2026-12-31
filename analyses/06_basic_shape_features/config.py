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

###### Three conditions, three DIFFERENT roles
#  This is an EXPLORATORY analysis (see README.md): instead of CAJAL's
#  Gromov-Wasserstein distance matrix, every question here is asked from
#  three basic scalar shape descriptors (area, eccentricity, solidity -
#  shared/shape_features.py) computed directly via
#  skimage.measure.regionprops_table - much cheaper than CAJAL (linear in
#  cell count, one array pass per frame, no mask cropping/padding, no
#  CAJAL run at all), at the cost of only capturing coarse whole-cell
#  shape, not the fine-grained outline detail CAJAL's point-cloud
#  representation can.
#
#  vem_1uM_144hrsbefore - reuses analysis 03's own '144hr' condition
#  exactly (day0_frame=7, frame 1 only): the ONLY one of the three
#  conditions with genuine PRE-TREATMENT imaging (frame 1 is 6 days
#  before vemurafenib is added), so it's the only one
#  notebooks/01_morphology_predicts_fate.ipynb asks "does pre-treatment
#  shape predict eventual fate?" about.
#
#  naive / vem_1uM - used by notebooks/02_relatedness_by_degree.ipynb
#  (does relatedness-driven morphological similarity decay across
#  generations?). Neither has a pre/post-drug split used here: naive is
#  never treated at all, and vem_1uM's own window below has no
#  genuinely-pre-treatment frames the way vem_1uM_144hrsbefore does (its
#  earliest available frame is already at or after drug addition) - so
#  naive serves as vem_1uM's control for this question instead (same
#  role it plays in analyses/04's before-drug/after-drug/naive design).
PRETREATMENT_CONDITION  = 'vem_1uM_144hrsbefore'
PRETREATMENT_DRUG       = repeat_drug(PRETREATMENT_CONDITION)
PRETREATMENT_DAY0_FRAME = 7          # frame 7 is day 0 (drug addition) - same as analyses/03's '144hr'
PRETREATMENT_FRAMES     = [1]        # frame 1 only - the only frame with no classification yet (see shared/lineage_fate.py)

RELATEDNESS_CONDITION_NAMES = ['naive', 'vem_1uM']

#  CONDITIONS: {condition_name: {'drug': ..., 'frames': [...] or None}}.
#  frames=None means "every available frame" - resolved two different
#  ways depending on the step: main.py discovers it straight from
#  COMBINED_MASKS_DIR via shared.shape_features.extract_condition_shape_features's
#  own frame auto-discovery (never an explicit, hardcoded cap); the
#  notebooks discover it from each condition's own extracted
#  {condition}_shape_features.csv (whatever frames main.py actually
#  found). Unlike analyses/01_naive_vs_vem's MAX_FRAME=13 cap (a CAJAL
#  sampling-budget restriction so a combined CAJAL run of both
#  conditions stays affordable) or analyses/05_vem_full_timecourse's own
#  restriction to vem_1uM ALONE (CAJAL's GW distance computation is
#  quadratic in cell count, so a full-timecourse, full-population run of
#  BOTH conditions together was judged too expensive there - see that
#  analysis's own config.py comment), this analysis drops CAJAL
#  entirely in favor of regionprops_table, which is cheap enough
#  (linear in cell count) to afford a full-timecourse, full-population
#  (no sampling budget at all) run of BOTH naive AND vem_1uM - the whole
#  point of this analysis existing is to see whether that's a usable
#  substitute for CAJAL's own quadratic-cost representation.
CONDITIONS = {
    PRETREATMENT_CONDITION: {'drug': PRETREATMENT_DRUG, 'frames': PRETREATMENT_FRAMES},
    'naive':                {'drug': repeat_drug('naive'),    'frames': None},
    'vem_1uM':               {'drug': repeat_drug('vem_1uM'), 'frames': None},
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
#  values live under. Only vem_1uM_144hrsbefore needs this: it's the
#  only condition here that resolves a frame-1 lineage's eventual
#  fate mixture (shared/lineage_fate.py) - naive/vem_1uM never touch
#  raw .mat lineage/clone files at all.
_RAW_DATA_ROOT = '/projects/b1042/GoyalLab/sohini/drug_response_morphology/raw_data'


def raw_drug_dir() -> str:
    return os.path.join(_RAW_DATA_ROOT, PRETREATMENT_DRUG)


#  lineage_table: file_idx, new_clone_id_global, old_clone_id_frame1 - see
#  shared/lineage_fate.py for exactly how these relate vem_1uM_144hrsbefore's
#  day-0 cells back to its frame-1 lineage.
def lineage_mat_path() -> str:
    return os.path.join(raw_drug_dir(), f'lineage_frame{PRETREATMENT_DAY0_FRAME}_to_frame1.mat')


#  cloneClassification - same file process_imaging_data's append_labels.py
#  reads; new_clone_id_global above is the 1-indexed row number into it.
def clone_kmeans_mat_path() -> str:
    return os.path.join(raw_drug_dir(), 'clone_kmeans_id.mat')


def metadata_csv_path(drug: str) -> str:
    return os.path.join(PROCESSED_DATA_DIR, f'{drug}_metadata.csv')


###### Classification scheme (from process_imaging_data's cloneClassification)
#  m_label: 1 = dying, 2 = persister, 3 = proliferator - confirmed stable
#  across every experiment. This mapping's biological basis (what the
#  upstream k-means clusters actually represent) isn't derivable from
#  this repo - confirm with whoever set up that clustering if you need
#  to verify it. See shared/classify.py.
#  Used two different ways here: by shared/lineage_fate.py (Analysis 1,
#  vem_1uM_144hrsbefore only) to classify each day-0 cell before rolling
#  its subclass up into each frame-1 lineage's fate-mixture percentages;
#  and by shared/lineage_tree.py's build_group_by_cell (Analysis 2,
#  naive/vem_1uM) to additionally match each relative pair's null on raw
#  m_label itself (not a derived subclass - see 02_relatedness_by_degree.ipynb's
#  own Method cell for why).
DYING_M_LABEL      = 1
PERSISTING_M_LABEL = 2
PROLIF_M_LABEL     = 3

#  Within m_label == 3, k_label splits slow vs fast proliferators - but
#  that k-means clustering is fit INDEPENDENTLY per raw experiment, so
#  which numeric k_label values mean 'slow' vs 'fast' isn't guaranteed
#  stable across conditions, or even across a repeat run of a condition
#  vs. its original run (see shared/repeat_mode.py). Only
#  PRETREATMENT_CONDITION actually needs a slow/fast scheme (Analysis 1
#  above) - naive/vem_1uM only use raw m_label (Analysis 2), never a
#  derived subclass. The SAME condition (vem_1uM_144hrsbefore) is also
#  used by analyses/03_vem_pretreatment - rather than each analysis
#  keeping its own independently-editable copy of that condition's
#  scheme (which nothing would keep in sync), this is loaded from
#  process_imaging_data/config.py's own PROLIF_K_LABELS_BY_CONDITION,
#  the one central place every analysis reads it from - see
#  shared/classify.py's load_central_prolif_scheme()/
#  resolve_prolif_k_labels().
PROLIF_K_LABELS_BY_CONDITION = load_central_prolif_scheme()

#  each condition gets its own output subtree - output/vem_1uM_144hrsbefore/,
#  output/naive/, output/vem_1uM/. repeat_output_dir() redirects this to a
#  sibling 'output_repeat' under repeat mode - since these subtrees are
#  keyed by CONDITION NAME, not by drug name, repeat_drug() above
#  wouldn't by itself change this path at all, so this is what actually
#  keeps a repeat run from overwriting the original's results.
OUTPUT_DIR = repeat_output_dir('output')


def output_dir(condition: str) -> str:
    return os.path.join(OUTPUT_DIR, condition)


def shape_features_csv_path(condition: str) -> str:
    '''
    Where main.py saves (and the notebooks read) this condition's own
    extracted basic shape features - the role CAJAL's own distance-matrix
    CSV plays for every other analysis (see root README's "Directory
    structure"), but for a per-cell scalar-feature table instead of a
    pairwise distance matrix.
    '''
    return os.path.join(output_dir(condition), f'{condition}_shape_features.csv')


###### Relatedness-by-degree parameters (notebooks/02_relatedness_by_degree.ipynb)
#  Sisters (1) through third cousins (4) - how many generations back the
#  shared ancestor sits (shared.lineage_tree.find_relative_pairs).
DEGREES = [1, 2, 3, 4]

#  A degree whose canonical pairs (shared.lineage_tree.canonical_index_pairs)
#  number fewer than this is skipped (plotted as None - see
#  shared.pair_similarity.plot_fold_change_by_degree) rather than reported
#  with a bootstrap CI computed from too few independent lineage trees to
#  be reliable (bootstrap_fold_change resamples at the TREE level - see
#  that function's own docstring - so a handful of surviving pairs can
#  mean just one or two independent trees behind the whole CI). 20 is a
#  defensible floor, not a derived threshold: enough that a handful of
#  unlucky tree draws can't flip the bootstrap median, but still low
#  enough that a real, further-degree relationship with a genuinely
#  smaller surviving population (higher degrees are rarer by
#  construction - fewer lineages survive long/deep enough to reach them)
#  isn't dropped outright.
MIN_PAIRS_PER_DEGREE = 20

#  shared/pair_similarity.py's pair_distance_permutation_test/
#  bootstrap_fold_change - same pattern as analyses/04's own config.py.
N_NULL_PER_PAIR = 100     # frame-, age-, and m_label-matched random pairs drawn per real pair
TEST_SEED       = 42

#  500, not analysis 04's own 2000 (that analysis's own config.py,
#  left alone - see this analysis's own notebooks/02_relatedness_by_degree.ipynb
#  module docstring/README for why this one is exploratory, not meant
#  to produce final publication-grade confidence intervals): this
#  analysis's full-timecourse, full-population run (no sampling budget
#  at all - see CONDITIONS's own comment above) means every bucket this
#  resamples is already well-populated, so 500 resamples still gives a
#  usably tight bootstrap CI for an exploratory look, at a fraction of
#  2000's own per-combination cost (this is exactly the sequential,
#  per-combination cost _run_degree_combination's own docstring points
#  to as what parallelizing across config.N_JOBS workers doesn't shrink
#  on its own). If a later result here is worth pinning down more
#  tightly, raise this back up and re-run just that one
#  (condition, feature, degree) combination rather than the whole thing.
N_BOOTSTRAP    = 500
BOOTSTRAP_SEED = 123   # different from TEST_SEED so bootstrap resampling noise isn't correlated with the main test's own null draw

#  Caps how many of a (condition, feature, degree) combination's own
#  REAL canonical pairs actually get fed into pair_distance_permutation_test/
#  bootstrap_fold_change (shared_logic.build_degree_result) - feature
#  EXTRACTION stays full-population regardless (config.py's own comment
#  on CONDITIONS above), this only bounds the STATISTICAL TEST's own
#  cost. Needed because, unlike MIN_PAIRS_PER_DEGREE's lower bound, there
#  is no upper bound on how many canonical pairs a full-timecourse,
#  full-population run can surface at degree=1 (sisters) - every
#  division event across every surviving lineage, potentially tens of
#  thousands - and bootstrap_fold_change's own cost scales linearly in
#  that count, redone from scratch on EVERY resample:
#  each of N_BOOTSTRAP=500 resamples redraws roughly
#  (this combination's own pair count) * N_NULL_PER_PAIR=100 individual
#  null-distance lookups, so the single slowest combination's own pair
#  count - not the number of CPU cores available to run the other 47
#  combinations alongside it - is what actually sets this notebook's
#  wall-clock floor (Amdahl's law: parallelizing across combinations
#  can't shrink any ONE combination's own sequential cost).
#  3000: at MAX_PAIRS_PER_COMBINATION=3000, N_NULL_PER_PAIR=100,
#  N_BOOTSTRAP=500, one combination's own worst-case cost is bounded at
#  3000 * 100 * 500 = 1.5e8 null-distance lookups - a couple of orders
#  of magnitude below the tens-of-thousands-of-pairs case this is meant
#  to cap, while still keeping a bootstrap sample two orders of
#  magnitude above MIN_PAIRS_PER_DEGREE=20 (comfortably enough real
#  pairs behind the tree-level resample for a trustworthy CI - this is a
#  compute cap, not a statistical correction, so it only ever matters
#  for the small number of combinations rich enough in surviving pairs
#  to need it in the first place).
MAX_PAIRS_PER_COMBINATION = 3000

#  distinct from TEST_SEED/BOOTSTRAP_SEED above for the same reason
#  those two are distinct from each other - which canonical pairs get
#  kept by the subsample is its own independent source of randomness,
#  and shouldn't be correlated with either the main test's null draw or
#  the bootstrap's own tree resampling.
PAIR_SAMPLE_SEED = 7

###### Fate-convergence parameters (notebooks/03_fate_convergence.ipynb)
#  Same floor as MIN_PAIRS_PER_DEGREE and the same reasoning (too few
#  pairs behind a tree-level bootstrap isn't trustworthy) - kept as its
#  own name because a "cluster" here is a (lin_id_a, lin_id_b) pair
#  combination, not a single lineage tree (see
#  shared_logic.build_fate_canonical_pairs).
MIN_PAIRS_PER_FRAME = MIN_PAIRS_PER_DEGREE

#  shared_logic.sample_cross_lineage_fate_pairs' own safety cap: give up
#  filling a (frame, same_fate/diff_fate) bucket once
#  FATE_PAIR_MAX_DRAWS_FACTOR * MAX_PAIRS_PER_COMBINATION draws have been
#  tried - a degenerate frame (e.g. only one lineage, or only one fate,
#  left) can't fill a bucket no matter how many draws are tried.
FATE_PAIR_MAX_DRAWS_FACTOR = 50

#  parallel jobs for notebooks/02_relatedness_by_degree.ipynb's own
#  (condition, feature, degree) combinations (cell 3's process_modality -
#  each combination's find_relative_pairs/canonical_index_pairs/
#  shared_logic.build_degree_result call is fully independent of every
#  other, including the N_BOOTSTRAP=500 sequential resamples inside it,
#  so farming them out via joblib.Parallel is what actually uses more
#  than one core here - same joblib.Parallel(n_jobs=...)(delayed(...)...)
#  pattern as analyses/03_vem_pretreatment's own N_JOBS (see that
#  analysis's config.py), just applied to this analysis's own
#  independent unit of work instead of CAJAL mask-type parallelism.
#  8, to match this analysis's own slurm_submit.sh --cpus-per-task=8 (far
#  fewer than analysis 03's 52 - this analysis's job is much lighter than
#  a CAJAL run, see this file's own module docstring). Running this
#  notebook locally/interactively instead of via slurm_submit.sh (e.g.
#  the whole reason this setting exists) should set this to however many
#  cores are ACTUALLY available there - leaving it at 8 would either
#  under-use a bigger workstation or silently oversubscribe a smaller
#  laptop, neither of which this hardcoded default can know in advance.
N_JOBS = 8
