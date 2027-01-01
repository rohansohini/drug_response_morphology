# Session handoff (2027-01-01)

Context for picking up this project in a fresh Claude Code session (e.g. on
Quest). Read this fully before doing anything. A companion `QUIZ.md` sits
next to this file — after reading this, answer it without peeking back at
this doc, so whoever's driving can confirm you actually absorbed it.

## What this repo is

Cell-morphology / lineage-tracking drug-response pipeline. Cells are
tracked across frames into lineages; each lineage eventually resolves to a
fate ("subclass"): `dying`, `persisting`, `slow_prolif`, `fast_prolif`.
Two parallel shape-measurement tracks exist:
- **CAJAL**: Gromov-Wasserstein shape distances between cell/nucleus point
  clouds extracted from masks — expensive, needs a CAJAL-specific conda
  env, run via SLURM.
- **"Basic shape features"**: cheap `regionprops_table` features (area,
  eccentricity, solidity, ...) per mask, no CAJAL needed.

`analyses/01` through `08` are independent analysis directories, each with
its own `config.py`, main script(s)/notebooks, README, and
`tests/analyses/<name>/`. `shared/` holds reusable modules imported by
multiple analyses. `process_imaging_data/` is the upstream pipeline that
produces each drug's `{drug}_metadata.csv` and `shape_features.csv`.

## The founder concept (central to 07 and 08)

A lineage's **founder** = the one cell that represents that lineage's
starting point, used to avoid pseudoreplication (averaging/testing on every
tracked row would massively overweight lineages with many descendants) and
to avoid correlated-sibling contamination (see analysis 04's mother-daughter
relatedness finding — siblings/cousins are not independent).

**Two different, both-correct definitions are in use, for different
reasons** — don't assume they're interchangeable:
- **Analysis 07** (`shared_logic.py`): builds the full segment tree via
  `build_segments`, picks the one segment per `lin_id` with `parent is
  None` and the earliest start frame. Works for any condition regardless
  of when day-0 falls, and supports averaging a founder's values across
  however many frames its root segment spans.
- **Analysis 08** (`select_cells.py`): just takes every `has_mask=True` row
  at `frame == 1` directly. Valid specifically because `vem_1uM`'s
  `day0_frame == 1` (frame 1 *is* day 0 — already-resolved `m_label`/
  `k_label`), and because CAJAL needs one single-frame mask snapshot per
  cell, not a multi-frame average. Also naturally immune to the pixel_dup
  bug below, since it filters to `has_mask=True` with no tree
  reconstruction to hide a phantom founder in.

## The pixel_dup bug (found and fixed this session — know this cold)

`shape_features.csv` (from `regionprops_table`) has no notion of tracks —
it extracts exactly one row per distinct mask *region*, keyed by `(frame,
pixel_id)`. `pixel_dup=True` means two different lineages' rows in the same
`(track, frame)` collide on the same `pixel_id`; both get `has_mask=False`.

The bug: analysis 07's founder-value lookup was keyed purely by `(frame,
pixel_id)`, not `(lin_id, frame, pixel_id)`. A phantom founder built from a
`has_mask=False` pixel_dup row would silently look up the *other*
lineage's real value at that same `(frame, pixel_id)` key — fabricating a
duplicate data point, or worse, borrowing the wrong lineage's fate label
entirely if the two colliding rows' `m_label`/`k_label` differed. This bug
was present in this session's earlier one-off barplot scripts too (now
deleted), so it likely affected a small number of founders in plots shown
earlier in the session, though pixel_dup is a minority mask-failure
category so the magnitude is probably small.

**Fix** (commit `a3fa7bf`): build a `valid_own_row` set of `(lin_id, frame,
pixel_id)` from `has_mask=True` rows only, and filter each founder's own
observations against it before extracting values/subclasses. Covered by a
dedicated regression test using mismatched `m_label`s between the colliding
rows so a future regression is loud, not silent. Check `shared_logic.py`
and `tests/analyses/07_shape_by_fate_founders/test_shared_logic.py` for the
exact mechanism if you touch founder-selection logic anywhere.

## Standing conventions (apply to every analysis, not just 07/08)

- `shared/repeat_mode.py`'s `REPEAT_RUN=1` env var redirects an analysis's
  drug names/`OUTPUT_DIR` to a `_repeat` sibling, baked in once at import
  time — a single process can't hold both views. **Analysis 07 is a
  deliberate, documented exception**: it loads all 4 runs (`naive`,
  `naive_repeat`, `vem_1uM`, `vem_1uM_repeat`) directly in its own
  `config.py`, bypassing the toggle, because its whole point is a
  side-by-side reproducibility comparison.
- Founder-level stats in analysis 07: Welch's t-test (primary, since
  sample sizes/variances are wildly unbalanced across fate classes) +
  Mann-Whitney (secondary robustness check), Benjamini-Hochberg FDR
  applied once across all 48 simultaneous comparisons.
- Git: always `git fetch origin main` and check
  `git rev-list --left-right --count origin/main...main` before pushing;
  merge via `git merge --no-edit FETCH_HEAD` if not `0 0`; never
  force-push. Never `git add -A`/`git add .` — stage explicit filenames.
  Run the full suite (`for f in $(find tests -name 'test_*.py'); do
  python3 "$f"; done`) before any commit touching `shared/`.
- Never trust a background agent's "done, all tests pass" report at face
  value — independently re-read the changed files and rerun the suite
  yourself before relaying it as complete. This caught the pixel_dup bug
  above; a second agent's analysis-08 deliverable was independently
  re-verified the same way and found clean.
- Commits end with an attribution footer (see any recent commit via
  `git log` for the exact format) — match whatever convention is active
  when you're committing, don't invent a new one.
- Treat the repo owner's email as private; never put it in anything
  pushed or sent externally.

## Where things stand right now

- **Analysis 07** (`shape_by_fate_founders`): fully built, tested, and has
  now been **run for real on Quest** (descriptive_summary.csv +
  significance_tests.csv + 3 plots, covering area/eccentricity/solidity ×
  nuc/cell × naive/vem_1uM/naive_repeat/vem_1uM_repeat). Key findings from
  that real run, in order of how much to trust them:
  - **Most robust / reproduces cleanly across both experiments**:
    eccentricity increases under `vem_1uM` for `dying`, `persisting`, and
    `slow_prolif` (both nuc and cell), and stays flat for `fast_prolif`
    (cell side especially, clean null in both runs). Solidity (cell)
    decreases under drug for `dying` and `slow_prolif` in both runs.
  - **A real, important caveat, confirmed directly from the data**: raw
    **area** measurements are comparatively batch-sensitive. Checked by
    comparing `naive` vs `naive_repeat` (no drug in either, so any shift
    is batch/calibration, not biology) — cell area drops 9-43% across
    every single fate class in the repeat run, a clean, consistent,
    one-directional shift with nothing to do with the drug. Eccentricity
    and solidity shift by only a few percent in the same comparison, no
    consistent direction. **Conclusion: trust the shape-ratio (eccentricity/
    solidity) findings over raw-area findings when comparing across the two
    experiments** — this was not yet formalized into the analysis code as
    an automatic check (see Pending below).
  - One specific area finding (`area/cell/dying`) **flips sign entirely**
    between original and repeat (naive>vem originally, naive<vem in
    repeat) — explained by the batch effect above, not a real reversed
    drug effect.
  - One area pattern the user flagged as the most interesting:
    `fast_prolif` founders are *bigger* under `vem_1uM` than naive
    `fast_prolif` founders (opposite of every other fate class, which
    shrinks under drug) — significant in the original run (nuc p=5.7e-8,
    cell p=0.021) but does **not** clearly replicate in the repeat (nuc
    null p=0.87; cell raw p=0.036 but fails BH correction, q=0.053). Call
    it a promising, unconfirmed lead, not an established finding — and
    note `vem_1uM` fast_prolif is the rarest class in the dataset (n=72
    original, n=12 repeat), so it's the least powered result here.
- **Analysis 08** (`vem_founder_cajal_fate`): fully built and independently
  verified by reading the code directly (`shared/fate_heatmap.py`,
  `fate_mixture.py`, `select_cells.py` all checked; full test suite
  reruns clean) — but **has not yet been run on real Quest data**. No
  real CAJAL/UMAP output, no real heatmap, no real permutation-test result
  exists yet. `HEATMAP_BINS=20`/`HEATMAP_MIN_COUNT=5`/`K_NEIGHBORS=10`/
  `N_PERMUTATIONS=10000` are untuned defaults, flagged for reconsideration
  once the real founder count/spread is visible.

## Two confounds surfaced by a comprehension check, worth knowing

A fresh session quizzed on this handoff independently caught two real
issues neither this doc nor the analysis-07 build process had flagged
clearly:

- **`fast_prolif`/`slow_prolif` cluster IDs are not comparable between
  `vem_1uM` and `vem_1uM_repeat`.** `PROLIF_K_LABELS_BY_CONDITION` in
  `process_imaging_data/config.py` gives `vem_1uM` a
  `{'slow': [1,2], 'fast': [3,4,5,6]}` split but `vem_1uM_repeat`
  `{'slow': [1,2,3], 'fast': [4,5,6]}` - cluster 3 switches sides. This is
  intentional (k-means is refit independently per run, so cluster IDs
  aren't meaningfully comparable across fits), but it means the "fast
  proliferator" label isn't even the same operational definition between
  the two experiments. This directly weakens (without necessarily
  refuting) the "vem_1uM fast_prolif founders grow under drug, but this
  doesn't clearly replicate" finding from analysis 07's real Quest run -
  the repeat's collapse to n=12 and failed replication could partly be a
  relabeling artifact rather than a real absence of the effect. The
  root README's own example table for this split was also misleadingly
  unqualified (fixed - it now says explicitly that it's `naive`/`vem_1uM`
  only, not universal).
- **Analysis 07's founder values conflate baseline and early-response
  shape for `vem_1uM`.** `shared_logic.py`'s `founder_level_values_from_data`
  averages a founder's feature value across every frame of its own root
  segment. Since `vem_1uM`'s `day0_frame == 1` (frame 1 is literally when
  the drug is added), that average can blend true pre-drug baseline shape
  with shape from however many subsequent frames the founder survives
  before first dividing. That means analysis 07 does NOT cleanly
  distinguish "is fate predetermined at baseline" from "how does shape
  change in early response to the drug" - those are two different
  questions, and only the pre-treatment analyses (03) that image before
  day 0 test the predetermination question cleanly.

## Pending / open threads

1. Analysis 08 needs an actual run on Quest: `cd
   analyses/08_vem_founder_cajal_fate && sbatch slurm_submit.sh` (and
   `slurm_submit_repeat.sh` for the repeat condition).
2. Consider formalizing the naive-vs-naive_repeat batch-effect check
   (pooled-across-fate-classes comparison) as an automatic part of
   analysis 07's output, rather than something computed ad hoc.
3. The `fast_prolif` area-growth pattern is unresolved — suggested next
   steps were (a) visually sanity-check the dozen repeat-run fast_prolif
   masks directly for segmentation artifacts, and (b) see whether
   analysis 08's CAJAL UMAP independently shows `fast_prolif` founders
   clustering distinctly in shape space.
4. `analyses/06_basic_shape_features/`'s original 7 one-off barplot
   scripts were deleted (superseded by analysis 07); the directory itself
   still exists for its other, unrelated notebook content (commit
   `3734509` etc.) — don't recreate the deleted scripts.
