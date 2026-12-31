import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, ListedColormap, BoundaryNorm


def compute_fate_grids(dim_0, dim_1, subclass, categories, bins=20, xlim=None, ylim=None, min_count=5):
    '''
    Bin cells into a 2D RECTANGULAR grid over an embedding's own
    dim_0/dim_1 coordinates (np.histogram2d, not matplotlib's hexbin -
    see shared/fate_heatmap.py's own module-level note / this analysis's
    README for why), and compute, per bin: the total cell count, each
    category's own FRACTION of cells within that bin, and the single
    dominant (most frequent) category.

    This is a genuine "continuous heatmap over the embedding" (every bin
    gets its own fraction, not just an outline at a few fixed density
    levels) - unlike shared/density_plots.py's plot_embedding_with_kde,
    which draws per-group KDE CONTOUR outlines instead.

    A bin's fraction/dominant values are masked out (NaN / None) if it
    holds fewer than `min_count` cells - mirrors
    shared/density_plots.py's own min_group_size/min_total_weight
    reasoning: an estimate from almost no data is noise, not signal.

    Inputs:
        dim_0, dim_1: (n,) embedding coordinates (e.g. from
                      shared.load_data.build_dataset's own dim_0/dim_1
                      columns)
        subclass:     (n,) category label per cell - every value must be
                      in `categories`
        categories:   fixed category list/order (e.g.
                      analyses/08_vem_founder_cajal_fate/fate_mixture.py's
                      CATEGORIES) - also fixes dict/array order below
        bins:         number of bins per axis (same for both axes)
        xlim, ylim:   (min, max) tuples fixing the grid's extent, or None
                      to use this call's own data range (pass explicit
                      limits to make two different modalities'/conditions'
                      heatmaps directly comparable, same reasoning as
                      shared.density_plots.export_kde_by_frame's own
                      fixed xlim/ylim)
        min_count:    bins with fewer cells than this are masked out
    Outputs:
        xedges, yedges: (bins+1,) bin edges, shared by every category
        counts:         (bins, bins) total cell count per bin
        fractions:      {category: (bins, bins) float array - that
                        category's fraction of cells in each bin, NaN
                        where counts < min_count}
        dominant:       (bins, bins) object array - the per-bin dominant
                        category (by raw count, ties broken by
                        `categories`' own order), or None where
                        counts < min_count
    '''
    dim_0    = np.asarray(dim_0, dtype=float)
    dim_1    = np.asarray(dim_1, dtype=float)
    subclass = np.asarray(subclass)

    assert len(dim_0) == len(dim_1) == len(subclass), (
        f"dim_0 ({len(dim_0)}), dim_1 ({len(dim_1)}), and subclass ({len(subclass)}) must be the same length"
    )
    assert len(dim_0) > 0, "no cells given - nothing to bin"

    unknown = set(np.unique(subclass).tolist()) - set(categories)
    assert not unknown, (
        f"subclass value(s) {sorted(unknown)} aren't in categories {categories} - "
        f"every cell must already have a resolved category before binning"
    )

    value_range = [
        xlim if xlim is not None else (dim_0.min(), dim_0.max()),
        ylim if ylim is not None else (dim_1.min(), dim_1.max()),
    ]
    counts, xedges, yedges = np.histogram2d(dim_0, dim_1, bins=bins, range=value_range)

    cat_counts = {}
    for category in categories:
        is_category = (subclass == category).astype(float)
        cat_count, _, _ = np.histogram2d(dim_0, dim_1, bins=[xedges, yedges], weights=is_category)
        cat_counts[category] = cat_count

    enough = counts >= min_count

    fractions = {}
    for category in categories:
        with np.errstate(invalid='ignore', divide='ignore'):
            frac = np.divide(cat_counts[category], counts, out=np.full_like(counts, np.nan), where=counts > 0)
        fractions[category] = np.where(enough, frac, np.nan)

    # dominant: argmax over categories' own counts (ties broken by
    # `categories`' own order, matching np.argmax's "first max wins"
    # behavior), masked to None wherever a bin has too few cells
    stacked     = np.stack([cat_counts[c] for c in categories], axis=-1)   # (bins, bins, n_categories)
    dominant_idx = np.argmax(stacked, axis=-1)
    dominant = np.empty(counts.shape, dtype=object)
    categories_arr = np.array(categories, dtype=object)
    dominant[:] = categories_arr[dominant_idx]
    dominant[~enough] = None

    return xedges, yedges, counts, fractions, dominant


def plot_fate_fraction_heatmap(ax, xedges, yedges, fraction_grid, overall_fraction, title, embedding_label, cmap='RdBu_r'):
    '''
    One category's own continuous fraction-per-bin heatmap - a diverging
    colormap CENTERED ON THAT CATEGORY'S OWN OVERALL (prior) FREQUENCY
    across every founder, so the plot directly shows ENRICHMENT (redder
    than the prior) vs. DEPLETION (bluer than the prior) in shape space,
    not just raw 0-100% fraction (which would make an already-rare fate
    look uniformly "cold" everywhere even if it's locally 5x enriched in
    one region).

    Inputs:
        ax:               matplotlib axis to plot on
        xedges, yedges:   from compute_fate_grids
        fraction_grid:    (bins, bins) from compute_fate_grids's own
                          fractions[category] - NaN bins are drawn as a
                          fixed "masked" color (ax.set_facecolor), not a
                          colormap endpoint, so "no data"/"too few
                          cells" is never visually confused with "0%
                          fraction"
        overall_fraction: that category's own overall frequency across
                          every founder (the colormap's center) - pass
                          the SAME value across every bin's panel of a
                          multi-panel figure only if comparing against
                          one shared prior; typically each category's
                          own prior
        title:            panel title
        embedding_label:  name of the embedding method, for axis labels
                          only (e.g. 'UMAP') - purely cosmetic
        cmap:             diverging colormap name
    Outputs:
        mesh: the QuadMesh (for an optional shared colorbar)
    '''
    ax.set_facecolor('#e8e8e8')   # masked ("too few cells") bins show through as this flat grey

    masked = np.ma.masked_invalid(fraction_grid)
    norm = TwoSlopeNorm(vmin=0.0, vcenter=overall_fraction, vmax=1.0)
    mesh = ax.pcolormesh(xedges, yedges, masked.T, cmap=cmap, norm=norm, shading='flat')

    ax.set_title(title)
    ax.set_xlabel(f'{embedding_label} 1')
    ax.set_ylabel(f'{embedding_label} 2')
    return mesh


def plot_dominant_fate_heatmap(ax, xedges, yedges, dominant_grid, categories, category_colors, title, embedding_label):
    '''
    A single categorical panel: each bin colored by its own dominant
    (most frequent) category, masked ("too few cells") bins shown in a
    fixed flat grey - a one-glance summary complementing the
    per-category fraction panels from plot_fate_fraction_heatmap (which
    show gradations WITHIN a single category; this shows which category
    "wins" each bin).

    Inputs:
        ax:               matplotlib axis to plot on
        xedges, yedges:   from compute_fate_grids
        dominant_grid:    (bins, bins) object array from
                          compute_fate_grids's own `dominant` output
        categories:       fixed category order (must match
                          category_colors' keys)
        category_colors:  {category: color} - also determines the
                          legend's order
        title:            panel title
        embedding_label:  see plot_fate_fraction_heatmap
    Outputs:
        mesh: the QuadMesh
    '''
    index_of = {category: i for i, category in enumerate(categories)}
    index_grid = np.full(dominant_grid.shape, -1, dtype=int)
    for category, idx in index_of.items():
        index_grid[dominant_grid == category] = idx

    masked = np.ma.masked_equal(index_grid, -1)
    ax.set_facecolor('#e8e8e8')

    cmap = ListedColormap([category_colors[c] for c in categories])
    norm = BoundaryNorm(np.arange(len(categories) + 1) - 0.5, cmap.N)
    mesh = ax.pcolormesh(xedges, yedges, masked.T, cmap=cmap, norm=norm, shading='flat')

    ax.set_title(title)
    ax.set_xlabel(f'{embedding_label} 1')
    ax.set_ylabel(f'{embedding_label} 2')
    return mesh
