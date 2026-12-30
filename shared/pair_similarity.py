import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu


def _draw_matched_null(dist_matrix, canonical_pairs, pool_by_frame_and_age_dict: dict,
                        n_null_per_pair: int, rng: np.random.Generator) -> np.ndarray:
    '''
    `dist_matrix` can be a dense (n, n) numpy array OR any object
    supporting the same `matrix[a, b]` equal-length-int-array indexing
    (e.g. shared.shape_features.LazyFeatureDistanceMatrix) - see
    pair_distance_permutation_test's own docstring for the full
    contract. This function only ever indexes it that one way, below.

    For each canonical pair's own (frame_a, age_a, group_a) and
    (frame_b, age_b, group_b) - group being, e.g., each side's own
    m_label fate class, if shared.lineage_tree.canonical_index_pairs was
    given a group_by_cell, or just None on both sides otherwise - draw
    n_null_per_pair individual frame-AND-age-(AND-group-, if used)
    matched random-pair distances (one side drawn from (frame_a, age_a,
    group_a)'s own pool, the other from (frame_b, age_b, group_b)'s) -
    grouped by distinct bucket-pair rather than looped one real pair at
    a time, since many real pairs typically share the same bucket and a
    vectorized draw per BUCKET-PAIR is far cheaper than one per real
    pair (this matters most inside bootstrap_cluster_effect_size, which
    redraws the whole null many times over).

    Matching on age as well as frame matters because a sister pair's own
    canonical observation is usually right at their shared division (age
    0 for both) - a null drawn from "everyone in that frame" would mix
    in cells at every OTHER age since their own last division, and if
    morphology drifts with age-since-division, age-synchronized sisters
    would look more alike than an age-mixed random pair even with zero
    real inherited similarity (see canonical_index_pairs' own docstring).
    Matching on group (when used) rules out the same shape of confound
    for any category that's both heritable along a lineage and
    correlated with morphology (e.g. m_label: assigned once per day-0
    cell and propagated to every descendant, so siblings/cousins are far
    more likely to share one than two random cells are).

    A drawn pair where both sides land on the SAME cell has distance 0 by
    definition, which would bias the null downward - only possible when
    (frame_a, age_a, group_a) == (frame_b, age_b, group_b) (pool_a and
    pool_b are otherwise disjoint, since an index belongs to exactly one
    bucket) - redraw just those positions. If that bucket has only ONE
    cell in it, every draw collides with itself and there is no valid
    null to redraw into - asserted below rather than looping forever,
    since this got more likely once a finer-grained group (e.g. m_label)
    narrows each bucket further.
    '''
    pairs_by_bucket_combo: dict[tuple[tuple, tuple], int] = {}
    for idx_a, idx_b, frame_a, frame_b, age_a, age_b, group_a, group_b, *_ in canonical_pairs:
        key = ((frame_a, age_a, group_a), (frame_b, age_b, group_b))
        pairs_by_bucket_combo[key] = pairs_by_bucket_combo.get(key, 0) + 1

    null_distances_parts = []
    for (bucket_a, bucket_b), count in pairs_by_bucket_combo.items():
        pool_a = np.asarray(pool_by_frame_and_age_dict[bucket_a])
        pool_b = np.asarray(pool_by_frame_and_age_dict[bucket_b])
        if bucket_a == bucket_b:
            assert len(pool_a) >= 2, (
                f"bucket {bucket_a} has only 1 CAJAL-embedded cell, but a real pair's own null needs "
                f"a DIFFERENT cell from the same (frame, age, group) bucket to compare against - every "
                f"draw would collide with itself forever. Widen the bucket (e.g. drop group-matching, "
                f"or relax age-matching) or increase the per-frame sample size."
            )
        n_draws = count * n_null_per_pair
        a = rng.choice(pool_a, size=n_draws)
        b = rng.choice(pool_b, size=n_draws)
        collision = a == b
        while collision.any():
            b[collision] = rng.choice(pool_b, size=collision.sum())
            collision = a == b
        null_distances_parts.append(dist_matrix[a, b])

    return np.concatenate(null_distances_parts) if null_distances_parts else np.array([])


def pair_distance_permutation_test(dist_matrix, canonical_pairs: list[tuple[int, int, int, int, int, int, int]],
                                    pool_by_frame_and_age_dict: dict, n_null_per_pair: int = 100,
                                    seed: int = 42) -> tuple[np.ndarray, np.ndarray, float, float]:
    '''
    Test whether a given set of real pairs (e.g. sister cell pairs, or
    cousin cell pairs) are morphologically more similar than a random
    pair drawn from the SAME FRAME AND AGE those real pairs actually came
    from - by comparing the FULL distribution of real pairs' own
    distances against a null distribution of INDIVIDUAL frame-and-age-
    matched random-pair distances, via a one-sided Mann-Whitney U test
    (are real distances stochastically SMALLER than random-pair
    distances).

    `canonical_pairs` (from shared.lineage_tree.canonical_index_pairs)
    gives exactly ONE observation per true relationship - not every
    surviving frame combination - so every value fed into this test is
    an independent observation of a DIFFERENT relationship, not the same
    relationship measured several times (see canonical_index_pairs' own
    docstring for why that matters: a Mann-Whitney U test assumes
    independence, and a sister pair observed across several frames each
    is not several independent sister pairs).

    The null is FRAME-AND-AGE-MATCHED: each real pair's own
    (frame_a, age_a)/(frame_b, age_b) picks which (frame, age) bucket the
    corresponding null draws come from, rather than pooling the null
    from any frame in the window, or from every age within a frame.
    Two confounds, independently ruled out this way:
      - FRAME: without frame-matching, a real pair (born together,
        imaged in the same field at the same time) would be compared
        against a null that could include any shared drift in
        morphology over time as if it were a relatedness signal - a
        simulation (no real inherited similarity, only a shared drift
        over time) found this alone could produce a spurious effect.
      - AGE (frames since each side's own last division, see
        canonical_index_pairs): a sister pair's canonical observation is
        usually right at their shared division (age 0 for both) - a
        null drawn from "everyone in that frame" regardless of age would
        mix in cells at every other age since their own last division,
        and if morphology drifts with age-since-division, age-
        synchronized sisters would look more alike than an age-mixed
        random pair even with zero real inherited similarity.

    This still doesn't account for a DIFFERENT kind of non-independence:
    pairs from the SAME lineage tree share ancestry (a cell can be
    sister to one sibling and cousin to several others) and so aren't
    fully independent of each other either - see
    bootstrap_cluster_effect_size for a cluster-level treatment of that.

    Also returns a rank-biserial correlation effect size alongside the
    p-value - bounded to [-1, 1] regardless of sample size, so it IS
    comparable in magnitude across relationships/groups/degrees the way
    a p-value isn't (see plot_pair_similarity_test).

    Inputs:
        dist_matrix:                anything supporting `matrix[idx_a, idx_b]`
                                    (scalar int pair) and `matrix[a, b]`
                                    (equal-length int array pair)
                                    indexing with "shape" (n, n) - either
                                    a dense (n, n) numpy array of
                                    morphological distances (e.g. CAJAL
                                    GW distances, loaded via
                                    shared.cajal.embed.load_distance_matrix)
                                    or a
                                    shared.shape_features.LazyFeatureDistanceMatrix
                                    (scalar-feature distances, computed
                                    on demand rather than precomputed -
                                    for populations too large to
                                    materialize an (n, n) array densely)
                                    - NOT a UMAP/PHATE projection, which
                                    distorts distances
        canonical_pairs:            [(idx_a, idx_b, frame_a, frame_b,
                                    age_a, age_b, group_a, group_b,
                                    lin_id), ...] from
                                    shared.lineage_tree.canonical_index_pairs -
                                    the actual sister (or cousin) pairs,
                                    one observation per relationship
                                    (group_a/group_b are None/None unless
                                    canonical_index_pairs was given a
                                    group_by_cell, e.g. m_label)
        pool_by_frame_and_age_dict: {(frame, age, group): [idx, ...]}
                                    from shared.lineage_tree.pool_by_frame_and_age -
                                    every embedded cell within the frame
                                    range being tested, grouped by its
                                    own (frame, age-since-last-division,
                                    group) (group always None unless
                                    pool_by_frame_and_age was given a
                                    group_by_cell too - must match
                                    canonical_pairs' own group_by_cell)
        n_null_per_pair:            number of frame-and-age-(and-group-,
                                    if used) matched random pairs drawn
                                    PER real pair, pooled into one null
                                    distribution
        seed:                        RNG seed, for reproducibility
    Outputs:
        observed_distances: (len(canonical_pairs),) the real pairs' own distances
        null_distances:      (len(canonical_pairs) * n_null_per_pair,)
                             frame-and-age-matched individual random-pair
                             distances
        p_value:              one-sided Mann-Whitney U p-value (alternative=
                              'less') - small means the real pairs are
                              consistently more similar than a random
                              pairing typically manages
        effect_size:          rank-biserial correlation, r = 1 - 2U/(n1*n2) -
                              positive means real pairs are stochastically
                              CLOSER than random pairs (the expected
                              direction), 0 means no difference from
                              random, negative means real pairs are
                              stochastically FARTHER than random pairs
    '''
    observed_distances = np.array([dist_matrix[idx_a, idx_b] for idx_a, idx_b, *_ in canonical_pairs])

    rng = np.random.default_rng(seed)
    null_distances = _draw_matched_null(dist_matrix, canonical_pairs, pool_by_frame_and_age_dict, n_null_per_pair, rng)

    result = mannwhitneyu(observed_distances, null_distances, alternative='less')
    p_value = result.pvalue
    effect_size = 1 - 2 * result.statistic / (len(observed_distances) * len(null_distances))
    return observed_distances, null_distances, p_value, effect_size


def _bootstrap_resampled_distances(dist_matrix, canonical_pairs: list[tuple[int, int, int, int, int, int, int]],
                                    pool_by_frame_and_age_dict: dict, n_null_per_pair: int, n_bootstrap: int, seed: int):
    '''
    Yields (observed_distances, null_distances) for each of n_bootstrap
    resamples of WHOLE LINEAGE TREES (by lin_id) with replacement, rather
    than individual pairs - shared by every bootstrap statistic below, so
    the resampling itself (and its RNG stream) lives in exactly one place.

    pair_distance_permutation_test already fixes two sources of
    non-independence (one observation per relationship, and a
    frame-and-age-matched null), but pairs from the SAME lineage tree
    still share ancestry - a cell can be sister to one sibling and
    cousin to several others, all within one tree - and a plain per-pair
    test doesn't account for that correlation. Resampling at the TREE
    level (not the pair level) is what correctly handles it: a bootstrap
    draw either includes or excludes an entire tree's own pairs
    together, never splits them up, so any within-tree correlation is
    preserved rather than broken the way resampling individual pairs
    would.

    Inputs:
        dist_matrix, pool_by_frame_and_age_dict, n_null_per_pair: see pair_distance_permutation_test
                         (dist_matrix: dense (n, n) array or
                         shared.shape_features.LazyFeatureDistanceMatrix)
        canonical_pairs: from shared.lineage_tree.canonical_index_pairs -
                         must carry each pair's own lin_id (its last element)
        n_bootstrap:     number of bootstrap resamples
        seed:            RNG seed, for reproducibility
    Outputs:
        (observed_distances, null_distances) per resample - a resample
        with zero surviving pairs (possible with very few lineages)
        yields nothing, so this can yield fewer than n_bootstrap times
    '''
    lin_ids = sorted({lin_id for *_, lin_id in canonical_pairs})
    assert lin_ids, "no canonical pairs to bootstrap - nothing to resample"

    pairs_by_lin: dict[int, list] = {}
    for pair in canonical_pairs:
        pairs_by_lin.setdefault(pair[-1], []).append(pair)

    rng = np.random.default_rng(seed)
    for _ in range(n_bootstrap):
        resampled_lin_ids = rng.choice(lin_ids, size=len(lin_ids), replace=True)
        resampled_pairs = [pair for lin_id in resampled_lin_ids for pair in pairs_by_lin[lin_id]]
        if not resampled_pairs:
            continue

        observed_distances = np.array([dist_matrix[idx_a, idx_b] for idx_a, idx_b, *_ in resampled_pairs])
        null_distances = _draw_matched_null(dist_matrix, resampled_pairs, pool_by_frame_and_age_dict, n_null_per_pair, rng)
        if len(null_distances) == 0:
            continue

        yield observed_distances, null_distances


def bootstrap_cluster_effect_size(dist_matrix, canonical_pairs: list[tuple[int, int, int, int, int, int, int]],
                                   pool_by_frame_and_age_dict: dict, n_null_per_pair: int = 100,
                                   n_bootstrap: int = 2000, seed: int = 42) -> np.ndarray:
    '''
    Bootstrap distribution of the rank-biserial effect size (see
    _bootstrap_resampled_distances for why resampling happens at the
    lineage-TREE level rather than the individual-pair level).

    Used to get a confidence interval on the effect size that properly
    accounts for within-tree correlation - e.g. a 95% CI excluding 0 is a
    formally justified "these cells are more related than chance"
    conclusion.

    Inputs:
        dist_matrix, pool_by_frame_and_age_dict, n_null_per_pair, n_bootstrap, seed: see _bootstrap_resampled_distances
                         (dist_matrix: dense (n, n) array or
                         shared.shape_features.LazyFeatureDistanceMatrix)
        canonical_pairs: see _bootstrap_resampled_distances
    Outputs:
        effect_sizes: (<= n_bootstrap,) one rank-biserial effect size per resampled set of trees
    '''
    effect_sizes = []
    for observed_distances, null_distances in _bootstrap_resampled_distances(
        dist_matrix, canonical_pairs, pool_by_frame_and_age_dict, n_null_per_pair, n_bootstrap, seed,
    ):
        result = mannwhitneyu(observed_distances, null_distances, alternative='less')
        effect_sizes.append(1 - 2 * result.statistic / (len(observed_distances) * len(null_distances)))

    return np.array(effect_sizes)


def bootstrap_fold_change(dist_matrix, canonical_pairs: list[tuple[int, int, int, int, int, int, int]],
                           pool_by_frame_and_age_dict: dict, n_null_per_pair: int = 100,
                           n_bootstrap: int = 2000, seed: int = 42) -> np.ndarray:
    '''
    Bootstrap distribution of FOLD CHANGE - median frame-and-age-matched
    random-pair distance divided by median real-pair distance - using the
    exact same tree-level resampling as bootstrap_cluster_effect_size
    (see _bootstrap_resampled_distances for why that matters).

    This is the "fold over random cells" number a bar chart reports (see
    plot_fold_change_bars), but with a proper bootstrap CI instead of a
    bare point estimate, and computed from the real CAJAL distance
    matrix plus a frame-and-age-matched null - never a UMAP/PHATE
    projection (which distorts distances) or a null pooled across every
    age-since-division in the frame (see pair_distance_permutation_test's
    own docstring for why both matter: either one alone can manufacture
    an apparent fold change with zero real inherited similarity).

    Fold > 1 means real pairs are CLOSER than random pairs (more
    similar, the expected direction if relatedness predicts morphology);
    fold == 1 means no difference; fold < 1 means real pairs are farther
    apart than random pairs.

    Inputs:
        dist_matrix, pool_by_frame_and_age_dict, n_null_per_pair, n_bootstrap, seed: see _bootstrap_resampled_distances
                         (dist_matrix: dense (n, n) array or
                         shared.shape_features.LazyFeatureDistanceMatrix)
        canonical_pairs: see _bootstrap_resampled_distances
    Outputs:
        fold_changes: (<= n_bootstrap,) one fold-change value per resampled set of trees
    '''
    fold_changes = []
    for observed_distances, null_distances in _bootstrap_resampled_distances(
        dist_matrix, canonical_pairs, pool_by_frame_and_age_dict, n_null_per_pair, n_bootstrap, seed,
    ):
        fold_changes.append(np.median(null_distances) / np.median(observed_distances))

    return np.array(fold_changes)


def plot_pair_similarity_test(observed: dict[str, tuple[np.ndarray, np.ndarray, float]],
                               title: str = None) -> plt.Figure:
    '''
    One violin per distribution. Each named group (e.g. 'sisters',
    'cousins') contributes a PAIR of violins - its own null (frame-
    matched random pairs) and its own real distances - side by side,
    not overlaid, and NOT sharing a single null across groups: the null
    is frame-and-age-matched to each group's own real pairs (see
    pair_distance_permutation_test), which generally differ from one
    group to the next (sisters' and cousins' own frame combinations
    aren't the same), so there's no longer one shared null that would
    make sense to draw only once.

    Each real group's own p-value goes into its own x-tick label, not a
    legend - with every distribution already at its own x position,
    there's no separate floating UI element (a legend box, a text
    annotation) that could ever end up overlapping anything else.

    Inputs:
        observed: {label: (distances, null_distances, p_value)}, e.g.
                  {'sisters': (array([...]), array([...]), 0.0083),
                   'cousins': (array([...]), array([...]), 0.11)}
        title:    plot title, or None for no title
    Outputs:
        fig: caller saves/closes this
    '''
    colors = ['tab:red', 'tab:blue', 'tab:green', 'tab:purple', 'tab:orange']
    assert len(observed) <= len(colors), f"plot_pair_similarity_test only has {len(colors)} colors defined"

    labels = []
    datasets = []
    violin_colors = []
    for i, (label, (distances, null_distances, p_value)) in enumerate(observed.items()):
        p_label = f'< {np.finfo(float).tiny:.1e}' if p_value == 0 else f'= {p_value:.4g}'
        labels.append(f'null\n({label})')
        datasets.append(null_distances)
        violin_colors.append('lightgrey')
        labels.append(f'{label}\n(p {p_label})')
        datasets.append(distances)
        violin_colors.append(colors[i % len(colors)])

    fig, ax = plt.subplots(figsize=(1.8 * len(datasets) + 1.5, 5))
    parts = ax.violinplot(datasets, showmedians=True)

    for body, color in zip(parts['bodies'], violin_colors):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.6)
    for key in ('cmedians', 'cmins', 'cmaxes', 'cbars'):
        parts[key].set_color('black')
        parts[key].set_linewidth(1)

    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    # log2 scale - CAJAL distances are strictly positive and right-skewed
    # (a handful of very dissimilar pairs stretch the tail out far), which
    # on a linear axis compresses the low end - where the real median
    # shift between distributions actually lives - into a sliver too
    # small to see by eye, even when Mann-Whitney correctly detects it
    ax.set_yscale('log', base=2)
    ax.set_ylabel('pairwise CAJAL distance (log₂ scale)')
    if title is not None:
        ax.set_title(title)

    fig.tight_layout()
    return fig


def plot_fold_change_bars(groups: dict[str, dict[str, np.ndarray | None]],
                           ylabel: str = 'morphology similarity\n(fold over random cells)',
                           title: str = None) -> plt.Figure:
    '''
    Grouped bar chart of fold change - one group of bars per outer key
    (e.g. a condition like 'untreated'/'vemurafenib'), one bar per inner
    key within that group (e.g. 'random cells', 'same family', 'sisters') -
    the same layout as a classic "fold over control" figure, but every
    bar backed by bootstrap_fold_change's own tree-level-resampled
    distribution rather than a bare point estimate: bar height is that
    distribution's median, and the error bar is its 2.5/97.5 percentile
    interval.

    A bar whose value is None (e.g. 'random cells', which is fold == 1
    by construction - it's the denominator these are fold changes
    RELATIVE TO, not itself an estimated quantity) is drawn at 1 with no
    error bar.

    Inputs:
        groups: {group_label: {bar_label: bootstrap_fold_change(...) or None}},
                e.g. {'untreated': {'random cells': None, 'same family': array([...]), 'sisters': array([...])},
                      'vemurafenib': {'random cells': None, 'same family': array([...]), 'sisters': array([...])}}
        ylabel: y-axis label
        title:  plot title, or None for no title
    Outputs:
        fig: caller saves/closes this
    '''
    base_colors = ['tab:grey', 'tab:blue', 'tab:orange', 'tab:green', 'tab:purple']
    assert len(groups) <= len(base_colors), f"plot_fold_change_bars only has {len(base_colors)} colors defined"

    fig, ax = plt.subplots(figsize=(1.8 * len(groups) + 1.5, 5))

    xticks, xticklabels = [], []
    for group_i, (group_label, bars) in enumerate(groups.items()):
        bar_labels = list(bars.keys())
        n_bars = len(bar_labels)
        bar_width = 0.8 / n_bars
        for bar_i, bar_label in enumerate(bar_labels):
            x = group_i - 0.4 + bar_width * (bar_i + 0.5)
            # lightest -> darkest across a group's own bars (matches the
            # usual reading order random -> same family -> sisters:
            # weakest to strongest relatedness)
            alpha = 0.3 + 0.7 * (bar_i / max(1, n_bars - 1))
            bootstrap = bars[bar_label]

            if bootstrap is None:
                ax.bar(x, 1.0, width=bar_width * 0.9, color=base_colors[group_i], alpha=alpha)
            else:
                median  = np.median(bootstrap)
                lo, hi  = np.percentile(bootstrap, [2.5, 97.5])
                ax.bar(x, median, width=bar_width * 0.9, color=base_colors[group_i], alpha=alpha,
                       yerr=[[median - lo], [hi - median]], capsize=4, ecolor='black')

            xticks.append(x)
            xticklabels.append(bar_label)

    ax.axhline(1.0, color='black', linestyle='--', linewidth=1)
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels, rotation=30, ha='right')
    ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)

    # draw the group labels (e.g. 'before-drug') below the rotated bar
    # labels, not fig.tight_layout()'s own bottom margin - tight_layout
    # only reserves room for the axes' real tick labels, and has no idea
    # this second row of text exists, so it would otherwise overlap the
    # rotated labels above it. Render once off-screen first to measure
    # how far those rotated labels actually extend below the axis (their
    # height varies with label length/figure width), then place the
    # group labels just under that, and only then reserve bottom margin
    # for both rows together.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tick_label_bottom_fig = min(
        label.get_window_extent(renderer).y0 for label in ax.get_xticklabels()
    )
    axis_bottom_fig = ax.get_window_extent(renderer).y0
    tick_label_depth_axes = (axis_bottom_fig - tick_label_bottom_fig) / ax.get_window_extent(renderer).height

    group_label_y = -(tick_label_depth_axes + 0.05)
    for group_i, group_label in enumerate(groups):
        ax.text(group_i, group_label_y, group_label, transform=ax.get_xaxis_transform(), ha='center', va='top',
                fontsize=11, fontweight='bold')

    fig.tight_layout()
    fig.canvas.draw()
    group_label_bottom_fig = min(
        t.get_window_extent(fig.canvas.get_renderer()).y0 for t in ax.texts
    )
    if group_label_bottom_fig < 0:
        # tight_layout() still doesn't know about the group labels - pad
        # the bottom margin by however far they poke past the figure's
        # own bottom edge
        fig_height_px = fig.get_window_extent(fig.canvas.get_renderer()).height
        extra = -group_label_bottom_fig / fig_height_px + 0.02
        fig.subplots_adjust(bottom=fig.subplotpars.bottom + extra)

    return fig


def plot_fold_change_by_degree(series: dict[str, dict[int, np.ndarray | None]],
                                xlabel: str = 'generations of relatedness (1 = sisters, 2 = cousins, ...)',
                                ylabel: str = 'morphology similarity\n(fold over random cells)',
                                title: str = None) -> plt.Figure:
    '''
    Line chart of fold change vs. generational distance - one line per
    named series (e.g. one line per basic shape feature, or one line per
    condition for a single fixed feature - this function doesn't care
    which; it just plots whatever bootstrap_fold_change distributions it
    was given per series per degree), showing how quickly relatedness-
    driven morphological similarity decays as the shared ancestor gets
    further back (degree 1 = sisters, 2 = cousins, 3 = second cousins,
    ...). The natural complement to plot_fold_change_bars' own grouped-
    bar view of the SAME bootstrap_fold_change numbers: that view puts
    each relationship in its own bar group, this one lays every degree
    out along a single continuous x-axis instead, which is what makes a
    decreasing trend visible as a trend rather than as several
    side-by-side bar heights you have to compare by eye.

    A missing degree for some series (bootstrap_fold_change was never
    run there - too few surviving pairs at that degree, see that
    function's own docstring) has a None value and must be SKIPPED
    entirely, not bridged by a straight line spanning the gap. Both are
    handled the standard matplotlib way: np.nan is plugged into that
    series' own y-values at the missing degree's x position (rather
    than just leaving that x position out of the series' own x array) -
    matplotlib naturally breaks a line at a NaN y-value instead of
    drawing a chord across it, whereas a sparser per-series x array
    would silently connect e.g. degree 1 straight to degree 4 if 2 and 3
    were missing, implying data that was never actually collected.

    Unlike plot_fold_change_bars/plot_pair_similarity_test, this DOES
    draw a legend - a deliberate deviation from their own no-legend
    convention, not an oversight: those two avoid a legend by putting
    each distribution's own label on its own x-tick, which only works
    because each distribution gets its own x position. Here every series
    shares the SAME x positions (the degrees), so there is no tick label
    left free to carry a per-series name instead - a legend is the only
    way left to tell the lines apart.

    Inputs:
        series: {series_label: {degree: bootstrap_fold_change(...) array,
                or None if that degree has too few pairs to plot}}, e.g.
                {'area':         {1: array([...]), 2: None, 3: array([...])},
                 'eccentricity': {1: array([...]), 2: array([...])}}
        xlabel: x-axis label
        ylabel: y-axis label
        title:  plot title, or None for no title
    Outputs:
        fig: caller saves/closes this
    '''
    base_colors = ['tab:grey', 'tab:blue', 'tab:orange', 'tab:green', 'tab:purple']
    assert len(series) <= len(base_colors), f"plot_fold_change_by_degree only has {len(base_colors)} colors defined"

    all_degrees = sorted({degree for degree_dict in series.values() for degree in degree_dict})

    fig, ax = plt.subplots(figsize=(1.2 * len(all_degrees) + 3, 5))

    for color, (series_label, degree_dict) in zip(base_colors, series.items()):
        medians = np.full(len(all_degrees), np.nan)
        lo_err  = np.full(len(all_degrees), np.nan)
        hi_err  = np.full(len(all_degrees), np.nan)
        for i, degree in enumerate(all_degrees):
            bootstrap = degree_dict.get(degree)
            if bootstrap is None:
                continue
            median = np.median(bootstrap)
            lo, hi = np.percentile(bootstrap, [2.5, 97.5])
            medians[i] = median
            lo_err[i]  = median - lo
            hi_err[i]  = hi - median

        ax.errorbar(all_degrees, medians, yerr=[lo_err, hi_err], marker='o', capsize=4,
                    color=color, label=series_label)

    ax.axhline(1.0, color='black', linestyle='--', linewidth=1)
    ax.set_xticks(all_degrees)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)
    ax.legend()

    fig.tight_layout()
    return fig
