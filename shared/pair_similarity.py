import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu


def _draw_frame_matched_null(dist_matrix: np.ndarray, canonical_pairs, pool_by_frame_dict: dict,
                              n_null_per_pair: int, rng: np.random.Generator) -> np.ndarray:
    '''
    For each canonical pair's own (frame_a, frame_b), draw n_null_per_pair
    individual frame-matched random-pair distances (one side drawn from
    frame_a's own pool, the other from frame_b's) - grouped by distinct
    (frame_a, frame_b) combination rather than looped one pair at a time,
    since many pairs typically share the same frame combination and a
    vectorized draw per GROUP is far cheaper than one per pair (this
    matters most inside bootstrap_cluster_effect_size, which redraws the
    whole null many times over).

    A drawn pair where both sides land on the SAME cell has distance 0 by
    definition, which would bias the null downward - only possible when
    frame_a == frame_b (pool_a and pool_b are otherwise disjoint, since
    an index belongs to exactly one frame) - redraw just those positions.
    '''
    pairs_by_frame_combo: dict[tuple[int, int], int] = {}
    for idx_a, idx_b, frame_a, frame_b, *_ in canonical_pairs:
        key = (frame_a, frame_b)
        pairs_by_frame_combo[key] = pairs_by_frame_combo.get(key, 0) + 1

    null_distances_parts = []
    for (frame_a, frame_b), count in pairs_by_frame_combo.items():
        pool_a = np.asarray(pool_by_frame_dict[frame_a])
        pool_b = np.asarray(pool_by_frame_dict[frame_b])
        n_draws = count * n_null_per_pair
        a = rng.choice(pool_a, size=n_draws)
        b = rng.choice(pool_b, size=n_draws)
        collision = a == b
        while collision.any():
            b[collision] = rng.choice(pool_b, size=collision.sum())
            collision = a == b
        null_distances_parts.append(dist_matrix[a, b])

    return np.concatenate(null_distances_parts) if null_distances_parts else np.array([])


def pair_distance_permutation_test(dist_matrix: np.ndarray, canonical_pairs: list[tuple[int, int, int, int, int]],
                                    pool_by_frame_dict: dict, n_null_per_pair: int = 100,
                                    seed: int = 42) -> tuple[np.ndarray, np.ndarray, float, float]:
    '''
    Test whether a given set of real pairs (e.g. sister cell pairs, or
    cousin cell pairs) are morphologically more similar than a random
    pair drawn from the SAME FRAMES those real pairs actually came from -
    by comparing the FULL distribution of real pairs' own distances
    against a null distribution of INDIVIDUAL frame-matched random-pair
    distances, via a one-sided Mann-Whitney U test (are real distances
    stochastically SMALLER than random-pair distances).

    `canonical_pairs` (from shared.lineage_tree.canonical_index_pairs)
    gives exactly ONE observation per true relationship - not every
    surviving frame combination - so every value fed into this test is
    an independent observation of a DIFFERENT relationship, not the same
    relationship measured several times (see canonical_index_pairs' own
    docstring for why that matters: a Mann-Whitney U test assumes
    independence, and a sister pair observed across several frames each
    is not several independent sister pairs).

    The null is FRAME-MATCHED: each real pair's own frame_a/frame_b picks
    which frame the corresponding null draws come from, rather than
    pooling the null from any frame in the window. Without this, a real
    pair (born together, imaged in the same field at the same time)
    would be compared against a null that could include any shared
    drift in morphology over time as if it were a relatedness signal -
    a simulation (no real inherited similarity, only a shared drift
    over time) found this alone could produce a spurious effect.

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
        dist_matrix:        (n, n) morphological distance matrix (e.g.
                            CAJAL GW distances) - NOT a UMAP/PHATE
                            projection, which distorts distances
        canonical_pairs:    [(idx_a, idx_b, frame_a, frame_b, lin_id), ...]
                            from shared.lineage_tree.canonical_index_pairs -
                            the actual sister (or cousin) pairs, one
                            observation per relationship
        pool_by_frame_dict: {frame: [idx, ...]} from
                            shared.lineage_tree.pool_by_frame - every
                            embedded cell within the frame range being
                            tested, grouped by its own frame
        n_null_per_pair:    number of frame-matched random pairs drawn
                            PER real pair, pooled into one null
                            distribution
        seed:               RNG seed, for reproducibility
    Outputs:
        observed_distances: (len(canonical_pairs),) the real pairs' own distances
        null_distances:      (len(canonical_pairs) * n_null_per_pair,)
                             frame-matched individual random-pair distances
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
    null_distances = _draw_frame_matched_null(dist_matrix, canonical_pairs, pool_by_frame_dict, n_null_per_pair, rng)

    result = mannwhitneyu(observed_distances, null_distances, alternative='less')
    p_value = result.pvalue
    effect_size = 1 - 2 * result.statistic / (len(observed_distances) * len(null_distances))
    return observed_distances, null_distances, p_value, effect_size


def bootstrap_cluster_effect_size(dist_matrix: np.ndarray, canonical_pairs: list[tuple[int, int, int, int, int]],
                                   pool_by_frame_dict: dict, n_null_per_pair: int = 100,
                                   n_bootstrap: int = 2000, seed: int = 42) -> np.ndarray:
    '''
    Bootstrap distribution of the rank-biserial effect size, resampling
    WHOLE LINEAGE TREES (by lin_id) with replacement rather than
    individual pairs.

    pair_distance_permutation_test already fixes two sources of
    non-independence (one observation per relationship, and a
    frame-matched null), but pairs from the SAME lineage tree still
    share ancestry - a cell can be sister to one sibling and cousin to
    several others, all within one tree - and a plain per-pair test
    doesn't account for that correlation. Resampling at the TREE level
    (not the pair level) is what correctly handles it: a bootstrap draw
    either includes or excludes an entire tree's own pairs together,
    never splits them up, so any within-tree correlation is preserved
    rather than broken the way resampling individual pairs would.

    Used to get a confidence interval on the effect size that properly
    accounts for this - e.g. a 95% CI excluding 0 is a formally
    justified "these cells are more related than chance" conclusion.

    Inputs:
        dist_matrix, pool_by_frame_dict, n_null_per_pair: see pair_distance_permutation_test
        canonical_pairs: from shared.lineage_tree.canonical_index_pairs -
                         must carry each pair's own lin_id (its 5th element)
        n_bootstrap:     number of bootstrap resamples
        seed:            RNG seed, for reproducibility
    Outputs:
        effect_sizes: (<= n_bootstrap,) one rank-biserial effect size per
                      resampled set of trees - a resample with zero
                      surviving pairs (possible with very few lineages)
                      contributes nothing, so this can have fewer than
                      n_bootstrap entries
    '''
    lin_ids = sorted({lin_id for *_, lin_id in canonical_pairs})
    assert lin_ids, "no canonical pairs to bootstrap - nothing to resample"

    pairs_by_lin: dict[int, list] = {}
    for pair in canonical_pairs:
        pairs_by_lin.setdefault(pair[-1], []).append(pair)

    rng = np.random.default_rng(seed)
    effect_sizes = []
    for _ in range(n_bootstrap):
        resampled_lin_ids = rng.choice(lin_ids, size=len(lin_ids), replace=True)
        resampled_pairs = [pair for lin_id in resampled_lin_ids for pair in pairs_by_lin[lin_id]]
        if not resampled_pairs:
            continue

        observed_distances = np.array([dist_matrix[idx_a, idx_b] for idx_a, idx_b, *_ in resampled_pairs])
        null_distances = _draw_frame_matched_null(dist_matrix, resampled_pairs, pool_by_frame_dict, n_null_per_pair, rng)
        if len(null_distances) == 0:
            continue

        result = mannwhitneyu(observed_distances, null_distances, alternative='less')
        effect_sizes.append(1 - 2 * result.statistic / (len(observed_distances) * len(null_distances)))

    return np.array(effect_sizes)


def plot_pair_similarity_test(null_distances: np.ndarray, observed: dict[str, tuple[np.ndarray, float]],
                               title: str = None) -> plt.Figure:
    '''
    One violin per distribution - the null (random pairs) plus one or
    more real relationships' own distance distributions (e.g. 'sisters',
    'cousins', 'naive') - side by side, not overlaid. Several
    relationships can still be compared against the exact same null on
    one plot, but as separate violins sharing one y-axis (pairwise
    distance) rather than alpha-blended histograms sharing one x-axis -
    the latter becomes hard to read once there are 2-3 distributions
    all piled on top of each other in the same region.

    Each real group's own p-value goes into its own x-tick label, not a
    legend - with every distribution already at its own x position,
    there's no separate floating UI element (a legend box, a text
    annotation) that could ever end up overlapping anything else.

    Inputs:
        null_distances: (n_null_samples,) from pair_distance_permutation_test -
                        must be the SAME null every `observed` entry was
                        actually compared against
        observed:       {label: (observed_distances, p_value)}, e.g.
                        {'sisters': (array([...]), 0.0083), 'cousins': (array([...]), 0.11)}
        title:          plot title, or None for no title
    Outputs:
        fig: caller saves/closes this
    '''
    colors = ['tab:red', 'tab:blue', 'tab:green', 'tab:purple', 'tab:orange']
    assert len(observed) <= len(colors), f"plot_pair_similarity_test only has {len(colors)} colors defined"

    labels = ['null\n(random pairs)']
    datasets = [null_distances]
    violin_colors = ['lightgrey']
    for i, (label, (distances, p_value)) in enumerate(observed.items()):
        p_label = f'< {np.finfo(float).tiny:.1e}' if p_value == 0 else f'= {p_value:.4g}'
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
