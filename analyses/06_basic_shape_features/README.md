# basic_shape_features

**This analysis is EXPLORATORY - it may or may not be kept long-term.** It exists to see whether three cheap, basic scalar shape descriptors - area, eccentricity, solidity (`shared/shape_features.py`, via `skimage.measure.regionprops_table`) - recover morphological signal similar to CAJAL's own Gromov-Wasserstein (GW) distance matrix, for two questions this repo has already asked with CAJAL: does pre-treatment shape predict eventual fate ([`analyses/03_vem_pretreatment`](../03_vem_pretreatment/README.md)), and does relatedness-driven morphological similarity decay across generations ([`analyses/04_vem_144hr_lineage_relatedness`](../04_vem_144hr_lineage_relatedness/README.md))? CAJAL's representation captures each cell's full outline shape; these three features only capture coarse, whole-cell shape summaries, so a basic feature is expected to carry *less* signal than CAJAL, if it carries any at all - the real question this analysis asks is whether that signal is zero, or just smaller.

**No CAJAL at all** - no mask cropping/padding (`shared/cajal/extract_masks.py`), no GW distance computation (`shared/cajal/run_cajal.py`), no UMAP/PHATE embedding. `regionprops_table` reads labeled pixel values directly off the combined mask TIFFs `process_imaging_data` already produces, in one call per frame per modality - linear in cell count, not quadratic the way CAJAL's own distance computation is. That's the whole point of this analysis: regionprops is cheap enough to afford running on an ENTIRE available timecourse, for an ENTIRE population (no sampling budget at all), for *two* conditions at once - something CAJAL's own quadratic cost made impractical (see `analyses/05_vem_full_timecourse`'s own config.py, which restricts to a single condition for exactly this reason).

---

## Three conditions, three different roles

- **`vem_1uM_144hrsbefore`** (`config.PRETREATMENT_CONDITION`) - reuses analysis 03's own `'144hr'` condition exactly (`day0_frame=7`, frame 1 only). The ONLY one of the three conditions with genuine **pre-treatment** imaging (frame 1 is 6 days before vemurafenib is added) - used by `notebooks/01_morphology_predicts_fate.ipynb`.
- **`naive`** and **`vem_1uM`** - used by `notebooks/02_relatedness_by_degree.ipynb` and `notebooks/03_fate_convergence.ipynb`, each over its OWN entire available timecourse (no frame cap, no sampling budget - see `config.py`'s own comment contrasting this with `analyses/01_naive_vs_vem`'s `MAX_FRAME=13` cap and `analyses/05`'s single-condition restriction, both driven by CAJAL's cost rather than any real scientific choice).

---

## `main.py`

Much simpler than 03/04's own `main.py` - no mask extraction, no CAJAL run. For each condition: loads its metadata (for a progress report only), then calls `shared.shape_features.extract_condition_shape_features(drug, condition, config.COMBINED_MASKS_DIR, frames=...)` and saves the result as `{condition}_shape_features.csv` under that condition's own `output/{condition}/` - the role CAJAL's own distance-matrix CSV plays for every other analysis. `frames=config.PRETREATMENT_FRAMES` (`[1]`) for `vem_1uM_144hrsbefore`; `frames=None` for `naive`/`vem_1uM`, which lets `extract_condition_shape_features` discover every available frame directly from the combined mask TIFFs on disk, rather than being capped to a hardcoded window.

---

## `notebooks/01_morphology_predicts_fate.ipynb`

Redoes analysis 03's `vem_1uM_144hrsbefore` question - does a cell's shape *before* treatment predict its eventual fate mixture (`shared/lineage_fate.py`, reused unchanged)? - with shape features instead of CAJAL distances. For each modality (cell, nucleus), runs **four** separate `knn_prediction_permutation_test` calls, not one:

1. **Combined**: `shared.shape_features.build_combined_feature_distance_matrix` across all 3 features (z-scored, Euclidean) - one "do these 3 features jointly predict fate" answer.
2. **Area alone**, **eccentricity alone**, **solidity alone** (`build_feature_distance_matrix`) - the three univariate breakdowns. Not every basic shape feature is necessarily predictive of fate, so these exist specifically to identify which one (if any) actually carries the signal - the combined test alone can't answer that.

8 tests total (4 feature sets x 2 modalities), each plotted as a real-vs-null violin pair (`shared.morphology_predicts_fate.plot_permutation_test`), with a final summary table of all 8 p-values/mean errors side by side.

`K_NEIGHBORS`/`N_PERMUTATIONS`/`SEED` are reused verbatim from analysis 03's own notebook - same question, different features, every other parameter held fixed so the comparison is fair.

---

## `notebooks/02_relatedness_by_degree.ipynb`

Generalizes analysis 04's sister (degree 1) / cousin (degree 2) test to **arbitrary degrees of relatedness** (`config.DEGREES = [1, 2, 3, 4]` - sisters through third cousins) via `shared.lineage_tree.find_relative_pairs(segments, degree)`, for `naive` and `vem_1uM`, each over its own full timecourse. Reuses `build_group_by_cell(full_metadata, 'm_label')` for the same reason analysis 04 added it (m_label is heritable along a lineage AND plausibly correlated with morphology - the same confound logic, not re-derived here).

For each (modality, condition, feature, degree): `find_relative_pairs` -> `canonical_index_pairs` -> skip (printing why) if fewer than `config.MIN_PAIRS_PER_DEGREE` canonical pairs survive -> `pair_distance_permutation_test` + `bootstrap_fold_change`, using **that feature's own** distance matrix (`build_feature_distance_matrix`, never the combined one - the question here is specifically whether each feature's own decay trend looks similar or different) and that condition's own frame-, age-, and m_label-matched null pool.

Two plot types per modality, both via `shared.pair_similarity.plot_fold_change_by_degree` (it doesn't care whether a "series" is a feature or a condition):

- **(a) Per-condition decay curves**: one figure per condition (`naive`, `vem_1uM`) - 3 series = the 3 features, degree on the x-axis. Shows whether each feature's own relatedness signal decays toward 1 (no better than random) as the shared ancestor gets further back.
- **(b) Condition-comparison curves**: one figure per feature (3 total) - 2 series = `naive` vs. `vem_1uM`, degree on the x-axis. `vem_1uM` has no genuinely pre-treatment window of its own to compare against internally, so `naive` serves as its control here instead - this is what answers "does vemurafenib change how much generational relatedness predicts morphology" directly.

Ends with a flat `plot_data.csv` export - one row per real/null distance per (modality, condition, feature, degree), same spirit as analysis 04's own export cell.

---

## `notebooks/03_fate_convergence.ipynb`

Opposite inclusion criterion from notebook 02: instead of within-lineage relative pairs, this asks
whether UNRELATED cells (different founding lineages - `lin_id` - entirely) that land on the SAME
eventual fate (`shared.classify.classify_subclass`) grow more morphologically similar to each other
over time than unrelated cells with DIFFERENT fates. For each (modality, condition, feature,
frame): samples cross-lineage pairs directly by rejection sampling (never enumerates a frame's own
full O(n^2) cross product - `shared_logic.sample_cross_lineage_fate_pairs`), capped at
`config.MAX_PAIRS_PER_COMBINATION` per (frame, pair-type) same as notebook 02's own cap, split into
same-fate/different-fate buckets, and tests each against a frame-AND-age-matched (but NOT
fate-matched - fate is what's being tested here) null via the SAME
`pair_distance_permutation_test`/`bootstrap_fold_change` calls notebook 02 makes
(`shared_logic.build_frame_fate_result`, a thin wrapper around `build_degree_result`). Plots
fold-change vs. FRAME via `shared.pair_similarity.plot_fold_change_by_degree` unchanged (that
function only ever sorts/plots whatever numeric keys its `series` dict holds - nothing in it is
specific to "degree").

---

## Configuration

`config.py`'s `CONDITIONS` dict holds each of the three conditions' own drug name and `frames` (an explicit list for `vem_1uM_144hrsbefore`, `None` for `naive`/`vem_1uM` - see `main.py` above). `_RAW_DATA_ROOT`/`raw_drug_dir()`/`lineage_mat_path()`/`clone_kmeans_mat_path()` are reused from analysis 03's own pattern, specific to `vem_1uM_144hrsbefore` (only it resolves a frame-1 lineage's eventual fate mixture - `naive`/`vem_1uM` never touch raw `.mat` lineage/clone files). `DEGREES` and `MIN_PAIRS_PER_DEGREE` (default 20 - see `config.py`'s own comment for why) control analysis 2's degree sweep and skip threshold; `N_NULL_PER_PAIR`/`TEST_SEED`/`N_BOOTSTRAP`/`BOOTSTRAP_SEED`/`MAX_PAIRS_PER_COMBINATION`/`PAIR_SAMPLE_SEED` follow the exact same pattern as analysis 04's own config.py, and are reused UNCHANGED by analysis 3 (`MIN_PAIRS_PER_FRAME` is just `MIN_PAIRS_PER_DEGREE` under its own name; `FATE_PAIR_MAX_DRAWS_FACTOR` is specific to analysis 3's own rejection-sampling pair selection - see `shared_logic.sample_cross_lineage_fate_pairs`). `output_dir()`/`shape_features_csv_path()` take a `condition` argument, same as every other analysis's per-condition path builders.

---

## Running

Follows the same pattern as every other analysis. See the root README's "Running an analysis" section:

```bash
cd analyses/06_basic_shape_features
sbatch slurm_submit.sh
```

Then open `notebooks/01_morphology_predicts_fate.ipynb`, `notebooks/02_relatedness_by_degree.ipynb`, and `notebooks/03_fate_convergence.ipynb` in Jupyter and run them top to bottom (03 reads the same `{condition}_shape_features.csv` 02 does - no separate extraction step needed).
