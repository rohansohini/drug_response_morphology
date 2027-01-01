# Handoff comprehension quiz

For whoever's driving the new session: after it reads `HANDOFF.md` (and
whatever else it needs from the repo), ask it these questions **without**
letting it re-read `HANDOFF.md` while answering, and check its answers
against the key at the bottom. The point is confirming it actually
understood the material, not that it can quote the doc back.

1. Analysis 07 and analysis 08 each define "founder" differently. What are
   the two definitions, and why is it correct for them to differ rather
   than being an inconsistency to fix?

2. Explain the pixel_dup bug in your own words: why did a phantom founder
   end up "borrowing" another lineage's value, and why was the old lookup
   key the root cause?

3. Why is analysis 08's `select_cells.py` naturally immune to the
   pixel_dup bug, without needing the same fix analysis 07 got?

4. A teammate wants to re-run analysis 07 but for a third condition, and
   wants to see all three runs (original, that condition, and its repeat)
   side by side in one process. Can they just set `REPEAT_RUN=1` and run
   it twice? Why or why not, and what does analysis 07 do instead?

5. Given the real Quest results, which feature (area / eccentricity /
   solidity) would you trust least for a claim that compares the original
   and repeat experiments directly, and what specific evidence from the
   naive-vs-naive_repeat comparison justifies that?

6. Is the "vem_1uM fast_prolif founders are bigger than naive fast_prolif
   founders" finding established, or still open? What specific numbers
   would you cite to justify your answer?

7. Has analysis 08 been run on real data yet? How do you know (i.e. what
   was actually verified about it, and what wasn't)?

8. Name two git/repo conventions this project expects that are easy to
   violate by accident if you're used to a more casual workflow.

---

## Answer key (for the person grading, not for the quizzed session)

1. Analysis 07 reconstructs the full lineage segment tree and picks each
   lineage's earliest root segment (supports multi-frame averaging).
   Analysis 08 just takes every row at frame 1 directly, because
   `vem_1uM`'s day0_frame is 1 (frame 1 cells already have resolved fate
   labels) and CAJAL needs one single-frame mask snapshot, not an average
   — so the simpler definition is the *more* appropriate one there, not a
   shortcut.
2. `shape_features.csv` has no track concept — it's one row per mask
   region, keyed only by `(frame, pixel_id)`. `pixel_dup` rows are
   cross-track collisions where two different lineages' rows land on the
   same `pixel_id` in the same frame; both get `has_mask=False`. The old
   code looked up a founder's value by `(frame, pixel_id)` alone, so a
   phantom founder built from a `has_mask=False` pixel_dup row would match
   the *other* (real, `has_mask=True`) lineage's row sharing that key and
   silently inherit its value/subclass.
3. It filters to `has_mask=True` rows only, directly, with no tree
   reconstruction — a `has_mask=False` pixel_dup row is simply excluded
   from selection entirely, so there's no phantom founder to go looking
   for a borrowed value in the first place.
4. No — `REPEAT_RUN` is read once at import time and bakes in one state
   for the whole process, so a single run can't represent two conditions'
   repeat-vs-original status simultaneously. Analysis 07 instead
   constructs all 4 runs' paths directly in its own `config.py`
   (bypassing the toggle entirely) specifically because side-by-side
   comparison is the point.
5. Area (especially cell area) — naive vs naive_repeat (no drug in
   either, so any shift is batch, not biology) showed cell area dropping
   9-43% across every fate class in the repeat run, with no consistent
   story on the nuc side either, while eccentricity/solidity shifted only
   a few percent with no consistent direction in the same comparison.
6. Still open/unconfirmed. Original run: significant in both nuc
   (p=5.7e-8) and cell (p=0.021). Repeat run: nuc is null (p=0.87), cell
   is significant by raw p (0.036) but fails the BH correction (q=0.053).
   Also the rarest class in the dataset (n=72 original, n=12 repeat) —
   too underpowered to call settled either way.
7. No. It was independently code-reviewed (fate_heatmap.py, fate_mixture.py,
   select_cells.py read directly, full test suite rerun clean) but never
   executed on real Quest data — no real CAJAL/UMAP/heatmap/permutation-test
   output exists yet.
8. E.g.: never `git add -A`/`git add .` (stage explicit files only);
   always fetch + check divergence before pushing, merge rather than
   force-push; run the full test suite before any commit touching
   `shared/`; never trust a subagent's self-reported "tests pass" without
   independently rereading the diff and rerunning the suite.
