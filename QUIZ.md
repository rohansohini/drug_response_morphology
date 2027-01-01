# Handoff comprehension quiz

For whoever's driving a new session: have it read `HANDOFF.md` first (and
check the repo's own READMEs/configs for anything the handoff doesn't
cover - don't let it guess), then ask these questions one at a time,
without letting it re-open either doc while answering. The point is
checking it understands the actual experiment and the questions being
asked of the data, not that it can recite the handoff back.

1. What is the biological experiment here: what's being treated, what
   drug, and what's being tracked over time to get from a single starting
   cell to an eventual outcome?

2. What are the four fate classes (`dying`, `persisting`, `slow_prolif`,
   `fast_prolif`) and what does each represent about how a cell responded
   to the drug?

3. What's the central question this line of work (basic shape features +
   CAJAL) is trying to answer - i.e. why do we care about a cell's shape
   in relation to its eventual fate at all?

4. Why does the pipeline distinguish a founder's shape at baseline from
   how shape changes over the course of drug treatment - why would those
   be two different, both-interesting questions? Does analysis 07
   actually keep them cleanly separate?

5. Why run the same comparison on an "original" and a "repeat" version of
   the experiment - what would it mean, scientifically, if a result held
   in one but not the other?

6. What's the difference between the cheap basic-shape-feature track
   (area/eccentricity/solidity) and the CAJAL Gromov-Wasserstein
   shape-distance track - why maintain both instead of just picking one?

7. In one sentence: what would an exciting, paper-worthy positive result
   out of this whole line of work actually look like?

8. Given everything explored so far is exploratory, what's the one
   specific thing you'd check or fix before trusting the "vem_1uM
   fast_prolif founders grow under drug" lead any further?

---

## Answer key (for the person grading, not for the quizzed session)

1. Melanoma cells, treated with 1µM vemurafenib (`vem_1uM`, a BRAF
   inhibitor) vs. untreated `naive` controls (other conditions exist too:
   `gem_2.5nM`, `tram_6nM`, and pre-treatment variants that start imaging
   days before the drug). Cells and nuclei are imaged, segmented, and
   tracked through divisions, linking each founding cell to all its
   descendants and to that lineage's eventual fate.
2. `dying` = lineage lost; `persisting` = survives with little/no net
   growth; `slow_prolif`/`fast_prolif` = keeps dividing under drug, slowly
   or quickly. These are readings of the names/rules, not something the
   repo states as biological ground truth - the README itself says the
   upstream k-means clusters' slow/fast meaning is domain knowledge that
   needs confirming per condition, not something derivable from the code.
   Naive cells get these labels too, describing untreated behavior rather
   than drug response there.
3. Whether a cell's shape carries information about its eventual fate,
   ideally visible before the outcome is - i.e. whether shape could serve
   as a cheap, non-destructive readout of the cell states underlying
   (not necessarily causing) drug survival/resistance.
4. Baseline shape tests whether fate is predetermined before treatment;
   shape change tests how cells respond/adapt once treated - either could
   be true without the other. **No, analysis 07 does not cleanly separate
   them for `vem_1uM`**: its founder values are averaged across every
   frame of the founder's root segment, and since `vem_1uM`'s day0_frame
   is 1 (frame 1 is when the drug is added), that average blends true
   pre-drug shape with however many early post-drug frames the founder
   survives before dividing. Only the pre-treatment analyses (imaging
   days before day 0) test predetermination cleanly.
5. Replication argues against the result being chance or a batch
   artifact; failure to replicate doesn't prove there's no effect (could
   be a batch effect, low power, or an inconsistent label scheme instead).
   Demonstrated directly: naive vs. naive_repeat (no drug in either) shows
   cell area shifting 9-43% across every fate class, evidence of a batch
   effect unrelated to biology.
6. Basic features are interpretable, cheap, and scale to every cell/frame
   but are coarse; CAJAL compares whole shape outlines and can catch
   what coarse features miss, at the cost of being quadratic in cell
   count and harder to interpret directly. Agreement between the two
   strengthens a finding.
7. Something like: "Before any drug is added, a melanoma cell's shape
   predicts whether its lineage will die, persist, or proliferate under
   vemurafenib - holding up in held-out lineages and an independent
   repeat experiment."
8. Check whether `vem_1uM`'s and `vem_1uM_repeat`'s `fast_prolif` actually
   mean the same thing: `PROLIF_K_LABELS_BY_CONDITION` gives `vem_1uM`
   `fast = [3,4,5,6]` but `vem_1uM_repeat` `fast = [4,5,6]` (cluster 3
   switched from fast to slow) - since k-means is refit independently per
   run, this is expected, but it means the repeat's small n=12 and failed
   replication could partly be a relabeling artifact rather than a real
   absence of the effect. Worth ruling that out before reading anything
   further into the repeat's null/borderline result.
