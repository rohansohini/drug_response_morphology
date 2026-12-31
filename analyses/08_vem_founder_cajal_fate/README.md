# vem_founder_cajal_fate

A fresh CAJAL run on **every `vem_1uM` founder** (frame 1, every
available cell, no sampling budget) with two things built on top of it:
a **continuous 2D-binned heatmap of fate over the UMAP embedding**, and a
**nearest-neighbor fate-consistency permutation test** run directly on
the real CAJAL GW distance matrix.

Unlike `analyses/03_vem_pretreatment`'s own frame-1 cells (`vem_1uM_48hrsbefore`/`vem_1uM_144hrsbefore`,
whose `day0_frame` is NOT 1, so `process_imaging_data` hasn't classified
them yet - each gets a fate-MIXTURE instead, via `shared/lineage_fate.py`),
`vem_1uM`'s own `day0_frame` IS 1 (`process_imaging_data/config.py`'s
`DAY0_FRAMES`) - frame 1 **is** day 0 for this condition, so every
founder already has a real, resolved `m_label`/`k_label` and a single
hard subclass (`dying`/`persisting`/`slow_prolif`/`fast_prolif`, via
`shared/classify.py`'s `classify_subclass()`). That single-fate-per-founder
property is what makes both analyses below possible without inventing
any new statistical machinery.

1. **Selects every founder** (`select_cells.select_founders`): `vem_1uM`,
   frame 1, `has_mask=True` - no sampling budget at all (unlike
   `analyses/01_naive_vs_vem`'s balanced-sampling `select_cells.py`), the
   same precedent `analyses/03_vem_pretreatment` already set for a
   single-frame, full-population run: one frame has far fewer cells than
   a multi-frame combined run, so no per-frame budget is needed to keep
   it affordable, and the whole point here is maximum statistical power
   with no artificial sparsity.
2. **Runs CAJAL** once per modality (cell, nucleus) on that selection.
3. **Fits a UMAP embedding** directly on the CAJAL distances (`shared/cajal/embed.py`)
   - PHATE is deliberately NOT fit here (unlike `analyses/01_naive_vs_vem`):
   the only use of an embedding in this analysis is the heatmap below,
   and the permutation test runs on the real distance matrix regardless.
4. **`notebooks/01_fate_heatmap.ipynb`**: a continuous, 2D-binned
   (rectangular-grid) heatmap of fate over the UMAP embedding - one panel
   per fate showing that fate's own enrichment (fraction per bin, on a
   colormap centered on its overall/prior frequency), plus one "dominant
   fate per bin" categorical summary panel. See that notebook's own
   markdown cell for the full design rationale (why a rectangular grid,
   not literally `hexbin`; why fraction-with-centered-colormap rather
   than raw density).
5. **`notebooks/02_nn_fate_consistency_permutation_test.ipynb`**: does a
   founder's nearest neighbors *in real CAJAL GW distance* share its
   fate more than chance? One-hot encodes each founder's single hard
   subclass (`fate_mixture.one_hot_mixture`) into the `(n, n_categories)`
   "mixture matrix" shape `shared/morphology_predicts_fate.py`'s existing,
   already-debugged `knn_prediction_permutation_test` expects (built
   originally for `analyses/03_vem_pretreatment`'s own fate-MIXTURE
   founders), and reuses that test completely unmodified - no new
   statistical test was written for this. See that notebook's own
   markdown cell for why this is a meaningfully different, complementary
   question to analysis 03's own predetermination result (a LOCAL
   nearest-neighbor test here vs. a GLOBAL linear-separability test
   there), not a redundant repeat of it.

---

## Configuration

`config.py` sets `CONDITION` (`vem_1uM`, via `repeat_drug()`) and `FRAMES`
(`[1]`, i.e. founders only), the classification scheme (see the root
README's "Classification scheme" section), CAJAL/mask-extraction
parameters, the UMAP seed, the nearest-neighbor permutation test's `k`/
`n_permutations`/seed (`K_NEIGHBORS=10`, matching `analyses/03_vem_pretreatment`'s
own equivalent call - no principled reason to use a different k here,
and it keeps the two analyses directly comparable), and the fate
heatmap's bin count / minimum-count-per-bin threshold.

`select_cells.py`'s `select_founders()` is the only selection logic -
no water-filling/allocation budget (unlike `analyses/01_naive_vs_vem`).

`fate_mixture.py`'s `one_hot_mixture()` is the one-hot-encoding helper
described above (point 5), with its own unit tests in
`tests/analyses/08_vem_founder_cajal_fate/test_fate_mixture.py`.

`shared/fate_heatmap.py`'s `compute_fate_grids()`/`plot_fate_fraction_heatmap()`/
`plot_dominant_fate_heatmap()` are the fate-heatmap building blocks
described above (point 4), with their own unit tests in
`tests/shared/test_fate_heatmap.py` (hand-computed small examples, not
just "it runs").

---

## Running

Follows the same pattern as every other analysis - see the root README's
"Running an analysis" section:

```bash
cd analyses/08_vem_founder_cajal_fate
sbatch slurm_submit.sh
```

**This cannot be run in a cloud/sandbox session.** `main.py` needs: (1) a
full `cajal`/`umap` conda environment (`drug_morpho`), which doesn't
install outside the real HPC cluster, and (2) the real raw/processed
`vem_1uM` data under `process_imaging_data/processed_data/` (real
`combined_masks/` TIFFs and `vem_1uM_metadata.csv`), which lives on
Quest, not in this repo checkout. Submit `slurm_submit.sh` on the real
cluster; once `main.py` has completed (`selected_metadata.csv`,
`cell_umap.npz`, `nuc_umap.npz`, `cell_qgw_075P_dists.csv`,
`nuc_qgw_075P_dists.csv` under `output/cajal_output/`), open the two
notebooks in `notebooks/` with Jupyter and run them top to bottom - no
further SLURM job needed, they just load the saved embedding/distance
matrix and metadata.

### How this was verified without real data

No raw `vem_1uM` data or CAJAL/UMAP installation is available in this
development session, so nothing above was run for real here. Instead,
following this repo's own established testing convention (see the root
README's "Testing" section - "the test suite needs no real data:
everything is synthetic"):

- `tests/analyses/08_vem_founder_cajal_fate/test_select_cells.py` -
  founder selection / subclass assignment, on hand-constructed synthetic
  metadata.
- `tests/analyses/08_vem_founder_cajal_fate/test_fate_mixture.py` -
  `one_hot_mixture()`, including hand-computed small examples and a
  direct end-to-end check that its output works unmodified as
  `knn_prediction_permutation_test`'s `mixture_matrix` argument.
- `tests/shared/test_fate_heatmap.py` - `compute_fate_grids()` against
  hand-computed small grids (e.g. 4 clean quadrants, one fate each; a
  known 3-dying/1-persisting mixed bin), the `min_count` masking rule,
  and the plotting functions ("runs without error" checks, same
  convention as `shared/morphology_predicts_fate.py`'s own
  `plot_permutation_test` tests).
- `tests/analyses/08_vem_founder_cajal_fate/test_main.py` - an **end-to-end
  dry run of `main.py` itself** on tiny synthetic combined-mask TIFFs and
  metadata: real selection, real mask extraction (`shared/cajal/extract_masks.py`
  has no heavy dependency and runs for real), with only the
  `cajal`/`umap`-conda-environment-only steps (`run_cajal`,
  `get_umap_embedding`) monkeypatched out - the same mocking pattern
  `tests/process_imaging_data/test_main.py` and `tests/shared/test_run_cajal.py`/
  `test_embed.py` already use elsewhere in this repo for exactly this
  reason. Confirms the selection -> mask-extraction -> CAJAL -> UMAP file
  layout end to end, and that every founder (not a sampled subset)
  survives extraction.
- Both notebooks' own core logic (not just their code compiling) was
  additionally run directly against small synthetic UMAP/distance-matrix
  data during development, confirming `compute_fate_grids` +
  `plot_fate_fraction_heatmap`/`plot_dominant_fate_heatmap` and
  `one_hot_mixture` + `knn_prediction_permutation_test` +
  `plot_permutation_test` all compose correctly end to end - this
  wasn't kept as a permanent test file (notebook *.ipynb logic isn't
  otherwise unit-tested in this repo), but every function it calls is
  independently unit-tested above.

Every file written here also passes `python3 -m py_compile`, and the
full repo test suite (`for f in $(find tests -name "test_*.py"); do
python3 "$f"; done`) passes with these additions included.

---

## Judgment calls for the first real run

- **`K_NEIGHBORS=10`** was carried over from `analyses/03_vem_pretreatment`
  for direct comparability - worth sanity-checking against the real
  founder count once it's known (a very different n founders might
  warrant revisiting k).
- **`HEATMAP_BINS=20`/`HEATMAP_MIN_COUNT=5`** are reasonable defaults, not
  tuned against the real embedding (which doesn't exist yet in this
  session) - once the real UMAP is fit, check whether 20x20 bins over the
  real founder count and spatial spread gives a sensible number of
  populated (non-masked) bins; adjust either constant if most bins end up
  masked (too few per bin) or if the heatmap looks under-resolved (too
  few, too-coarse bins).
- **Per-fate colormap scaling**: `plot_fate_fraction_heatmap` centers its
  diverging colormap on each fate's OWN overall frequency - this means
  the four per-fate panels of one figure are NOT on a shared, single
  colorbar scale (each has its own center). That was a deliberate choice
  (a rare fate's modest absolute enrichment would otherwise look
  invisible next to a common fate's larger one on a shared scale) - but
  worth confirming this is the comparison you actually want once the
  real data's fate balance is known.
