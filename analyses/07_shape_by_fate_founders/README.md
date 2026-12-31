# shape_by_fate_founders

A founder-level, statistically-tested look at whether the three basic shape descriptors from
[`analyses/06_basic_shape_features`](../06_basic_shape_features/README.md) - area, eccentricity, solidity
(`shared/shape_features.py`) - differ by eventual fate, whether vemurafenib (`vem_1uM`) shifts them relative
to `naive`, and whether that shift reproduces in an independent repeat experiment.

**This analysis re-extracts nothing.** It reads analysis 06's own already-computed
`{condition}_shape_features.csv` and `process_imaging_data`'s `{drug}_metadata.csv` directly, for all four of
`naive`, `vem_1uM`, `naive_repeat`, `vem_1uM_repeat`. **It assumes analysis 06 has already been run twice** -
once normally and once with `REPEAT_RUN=1` - so both `analyses/06_basic_shape_features/output/` and
`.../output_repeat/` already exist on disk (see analysis 06's own README and the root README's "Repeat
experiments" section).

---

## The core question, and the unit of replication

For each (modality, feature) combination, is a cell's shape associated with its eventual fate
(`dying`/`persisting`/`slow_prolif`/`fast_prolif` - `shared/classify.py`)? Naively answering this from every
tracked row, or even from every segment in a lineage's division tree, would be pseudoreplication: the same
physical cell is tracked across many frames (many rows, one cell), and segments sharing a `lin_id` are
morphologically correlated (confirmed by this repo's own relatedness result in
[`analyses/04_vem_144hr_lineage_relatedness`](../04_vem_144hr_lineage_relatedness/README.md)).

The unit of replication here is therefore each lineage's own **founder segment**: the one segment with
`parent is None` and the earliest starting frame (`shared.lineage_tree.build_segments` - a `lin_id` can have
more than one `parent is None` segment if a tracking gap orphans a later fragment; the earliest-starting one
is the true founder). A founder's own value for a feature is the mean of that feature across whichever of its
own frames have a valid, extracted mask; its fate label is the single subclass shared by all of its own
observations. This is exactly the logic several one-off exploratory scripts in analysis 06 used to implement
once per (modality, feature) combination by hand - factored out **once**, here, as
`shared_logic.founder_level_values()` (its DataFrame-level core, `founder_level_values_from_data()`, is what
`tests/analyses/07_shape_by_fate_founders/test_shared_logic.py` exercises directly).

---

## Four runs, loaded side by side (not via `REPEAT_RUN=1`)

The whole point of this analysis is a direct, side-by-side reproducibility check - so it needs both an
original run's and its repeat's data loaded in the *same* process at once. `shared/repeat_mode.py`'s
`REPEAT_RUN=1` toggle can't hold two states in one process (every analysis's own `config.py`, analysis 06's
included, bakes repeat-or-not into its own drug names/`OUTPUT_DIR` once, at import time). Rather than
requiring a re-run of analysis 06 with the env var toggled and a by-hand diff of two separate output trees,
this analysis's own `config.py` constructs both sets of paths directly (`config.RUNS`) - a deliberate,
documented departure from the rest of this repo's "an analysis never knows repeat mode exists" convention,
made specifically because this analysis's point is the comparison itself.

---

## `main.py`

For each of the 4 runs x 2 modalities x 3 features (24 combinations), loads that combination's own founder-level
values once (`load_all_founder_values`), then:

1. **Descriptive summary** (`build_descriptive_table`) - mean, SEM, n per (feature, modality, run, fate class);
   printed as an aligned plain-text table (`shared_logic.format_table`) and saved to
   `output/descriptive_summary.csv`.
2. **Significance tests** (`build_significance_table`) - for each (feature, modality, fate class), two
   independent two-sample comparisons: `naive` vs. `vem_1uM` (does the drug shift this feature?) and
   `naive_repeat` vs. `vem_1uM_repeat` (does that shift reproduce?). 3 features x 2 modalities x 4 fate
   classes x 2 comparisons = 48 tests, printed as an aligned table and saved to `output/significance_tests.csv`.
3. **Plots** (`plot_feature`) - one figure per feature (3 total), each with 2 subplots (`nuc` | `cell`): 4 fate
   classes on the x-axis, 4 bars per class (`naive`, `naive_repeat`, `vem_1uM`, `vem_1uM_repeat`), error bars =
   SEM. `naive`/`naive_repeat` share one color, `vem_1uM`/`vem_1uM_repeat` share another; a repeat's own bar is
   hatched so a reproducibility check is visually immediate. Saved to `output/plots/{feature}_by_fate_founders.png`.

This only reads already-computed CSVs and does lightweight pandas/scipy work - cheap enough to run directly on
a login node, but a `slurm_submit.sh` is included too for consistency with every other analysis in this repo:

```bash
cd analyses/07_shape_by_fate_founders
python3 main.py
# or: sbatch slurm_submit.sh
```

---

## Statistical tests (`shared_logic.py`)

**Primary test: Welch's t-test** (`scipy.stats.ttest_ind(..., equal_var=False)`) - founder-level values are
roughly continuous per-lineage means, and this repo's own sample sizes are wildly unbalanced between
conditions/fate classes (e.g. `persisting` was n=46 under `naive` vs. n=2888 under `vem_1uM` in an earlier,
per-script run of this same comparison). Welch's test assumes neither equal variance nor equal n, unlike a
pooled-variance Student's t-test, making it the safer default regardless of how each group's own variance
happens to compare.

**Secondary check: Mann-Whitney U** (`scipy.stats.mannwhitneyu`), reported alongside the Welch result (raw
p-value only, no stars, not part of the FDR family below) - a founder-level mean is an average over a
segment's own frames so it's less extreme-skewed than a single raw cell measurement, but it still carries no
guarantee of near-normality, and a small group (e.g. n=46) is exactly where a few outlying lineages could
otherwise drive a t-test's result on its own. It's a robustness diagnostic, not an independently-corrected
second verdict.

**Multiple comparisons**: 48 simultaneous tests in one pass (4 fate classes x 3 features x 2 modalities x 2
comparisons) get a **Benjamini-Hochberg FDR correction**, applied once across the whole family
(`shared_logic.benjamini_hochberg`) rather than per-feature or per-modality. BH controls the *false discovery
rate* (expected proportion of false positives among the q<0.05 hits) - the standard, less conservative
alternative to a flat Bonferroni correction for a family this size, chosen because this analysis's point is to
see *which* of several related comparisons hold up and replicate, not to protect one pre-registered hypothesis
at all costs. Significance stars (`*` q<0.05, `**` q<0.01, `***` q<0.001) are based on the BH-adjusted
**q-value**, not the raw p-value - both are printed, so a reader can see the difference FDR correction makes.

---

## Testing

`tests/analyses/07_shape_by_fate_founders/test_shared_logic.py` - run directly:

```bash
python3 tests/analyses/07_shape_by_fate_founders/test_shared_logic.py
```

Exercises `founder_level_values_from_data` end to end on 4 synthetic lineages (a non-dividing lineage, a
dividing lineage, a tracking-gap-orphaned fragment, and a pixel_dup-style ambiguous duplicate key), confirming
the exact expected founder/value/subclass for each, plus the two safety assertions it relies on (a genuinely
ambiguous has_mask=True duplicate, and a segment whose own observations somehow span two subclasses - both
must raise, not resolve silently). Also sanity-checks `welch_ttest`/`mannwhitney_u`/`benjamini_hochberg`/
`significance_stars` against synthetic distributions with a known answer (a huge true mean difference comes
back significant with the correctly-signed statistic; two draws from the same distribution usually don't;
BH q-values are never smaller than their own raw p-value and flag a small, known set of real effects mixed
into many nulls).
