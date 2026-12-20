import os

import numpy as np
import pandas as pd
import tifffile
import matplotlib.pyplot as plt
from IPython.display import display
from sklearn.cluster import KMeans

from shared.cajal.extract_masks import extracted_mask_paths
from shared.load_data import parse_label

# every analysis using this module already uses all 10 matplotlib
# 'tab:*' colors elsewhere for something else (condition, subclass, or
# group labels - e.g. CONDITION_COLORS/SUBCLASS_COLORS/GROUP_COLORS in
# various notebooks) - reusing any of them here for k-means REGIONS
# would make two unrelated categories look like the same thing across
# different plots. These 5 (yellow, magenta, teal, navy, maroon) were
# picked to stay visually distinct from every 'tab:*' color already in
# use, and from each other.
REGION_COLORS = ['#ffe119', '#f032e6', '#008080', '#000075', '#800000']


def assign_kmeans_regions(df, n_regions, seed=42):
    '''
    K-means cluster df's 2D embedding into n_regions groups.

    This is a VISUAL grouping only - it just partitions the picture into
    a few areas to show a representative shape for. Which cell represents
    each area is decided separately, on the real CAJAL distance matrix
    (see pick_region_medoid), never on dim_0/dim_1.

    Inputs:
        df:        must have: dim_0, dim_1
        n_regions: number of clusters
        seed:      KMeans random_state, for reproducibility
    Outputs:
        df: a copy of the input, plus an int 'region' column (0-indexed cluster id)
    '''
    km = KMeans(n_clusters=n_regions, random_state=seed, n_init=10)
    labels = km.fit_predict(df[['dim_0', 'dim_1']].to_numpy())

    df = df.copy()
    df['region'] = labels
    return df


def crop_cell_shape(mask_path, pixel_id, half_width=150):
    '''
    Isolate one cell's own shape out of a shared per-frame mask TIFF
    (shared.cajal.extract_masks' own output - every sampled cell in that
    frame is in the same file, labeled by pixel_id), cropped to a fixed
    (2*half_width, 2*half_width) box centered on that cell, with every
    other cell's pixels zeroed out. Always returns the same shape
    regardless of where the cell sits in the frame (zero-padded at the
    image's edges if the box would otherwise run off it), so every
    region's representative shape is directly comparable/stackable.

    Inputs:
        mask_path:  path to the extracted {drug}_frame_NN_{cell,nuc}_mask_sampled.tiff
        pixel_id:   this cell's label within that mask
        half_width: half the crop's side length in pixels - must be large
                    enough to contain the cell's own full extent; prints
                    a warning (does not raise) if it wasn't, since a
                    missed cell shouldn't crash the whole plot
    Outputs:
        crop: (2*half_width, 2*half_width) array, same dtype as the mask,
              zero everywhere except this cell's own pixels
    '''
    mask = tifffile.imread(mask_path)
    coords = np.argwhere(mask == pixel_id)
    assert len(coords) > 0, f"pixel_id {pixel_id} not found in {mask_path}"

    row_min, col_min = coords.min(axis=0)
    row_max, col_max = coords.max(axis=0)
    center_row, center_col = coords.mean(axis=0).round().astype(int)

    side = 2 * half_width
    crop = np.zeros((side, side), dtype=mask.dtype)

    # the box we'd like, centered on the cell, before clipping to the image
    row0, row1 = center_row - half_width, center_row + half_width
    col0, col1 = center_col - half_width, center_col + half_width

    # clip to the image's actual bounds, and shift the destination slice
    # in `crop` by the same amount, so a box that runs off the edge still
    # lands in the right place rather than wrapping or misaligning
    src_row0, src_row1 = max(row0, 0), min(row1, mask.shape[0])
    src_col0, src_col1 = max(col0, 0), min(col1, mask.shape[1])
    dst_row0, dst_col0 = src_row0 - row0, src_col0 - col0

    window = mask[src_row0:src_row1, src_col0:src_col1]
    cell_only = np.where(window == pixel_id, window, 0)
    crop[dst_row0:dst_row0 + cell_only.shape[0], dst_col0:dst_col0 + cell_only.shape[1]] = cell_only

    if row_min < row0 or row_max >= row1 or col_min < col0 or col_max >= col1:
        print(
            f"  WARNING: half_width={half_width} is too small to fully contain pixel_id "
            f"{pixel_id} in {mask_path} - its shape is clipped in this crop. Increase "
            f"half_width and re-run to fix."
        )

    return crop


def build_label_to_index(labels):
    '''
    Map every distance-matrix label to its row/col index, keyed by
    (condition, frame, pixel_id).

    Keyed by condition too (unlike shared.clonal_dynamics' single-
    condition (frame, pixel_id) mapping) because several analyses using
    this module (e.g. naive_vs_vem, multi_drug_comparison) embed more
    than one condition in the SAME distance matrix, where (frame,
    pixel_id) alone is not unique.

    Inputs:
        labels: from shared.cajal.embed.load_distance_matrix -
                '{condition}_frame_{frame}_pixel_{pixel_id}', same order
                as the matrix's rows/cols
    Outputs:
        label_to_index: {(condition, frame, pixel_id): row/col index}
    '''
    label_to_index = {}
    for i, label in enumerate(labels):
        key = parse_label(label)
        assert key not in label_to_index, f"duplicate distance-matrix label {label!r}"
        label_to_index[key] = i
    return label_to_index


def pick_region_medoid(region_df, dist_matrix, label_to_index, chunk_size=2048):
    '''
    The one cell in a region with the lowest mean real CAJAL distance to
    every other cell in that same region (the medoid) - the most
    centrally-located cell in TRUE morphology space, not the UMAP/PHATE
    2D projection (which distorts distances, so "closest to the region's
    average point in the picture" is not guaranteed to be the cell with
    the most typical actual shape). Same idea as
    shared.clonal_dynamics.pick_clone_medoid, applied to a k-means region
    instead of a clone.

    Every row of region_df must resolve to the distance matrix: the
    embedding was fit on that same matrix, so a row that doesn't resolve
    means the embedding and matrix passed in don't belong together
    (wrong modality/analysis), and silently dropping it would hide that.

    Inputs:
        region_df:      one region's own rows (has condition, frame, pixel_id)
        dist_matrix:    (n, n) real CAJAL GW distance matrix, the SAME
                        modality the embedding region_df came from
        label_to_index: from build_label_to_index(that matrix's labels)
        chunk_size:     rows of the region's distance submatrix summed
                        at a time, so a large region never needs its
                        whole (m, m) submatrix copied into memory at once
    Outputs:
        medoid_row: the region_df row (a pandas Series) for the medoid cell
    '''
    assert len(region_df) > 0, "empty region - can't pick a medoid"

    keys = list(zip(region_df['condition'], region_df['frame'].astype(int), region_df['pixel_id'].astype(int)))
    missing = [k for k in keys if k not in label_to_index]
    assert not missing, (
        f"{len(missing)}/{len(keys)} cells in this region have no row in the distance matrix "
        f"(e.g. {missing[:3]}) - the embedding and distance matrix passed in don't match"
    )

    indices = np.array([label_to_index[k] for k in keys])
    row_sums = np.empty(len(indices))
    for start in range(0, len(indices), chunk_size):
        rows = indices[start:start + chunk_size]
        row_sums[start:start + chunk_size] = dist_matrix[np.ix_(rows, indices)].sum(axis=1)

    # every row's sum covers the same m cells (incl. a zero self-distance),
    # so argmin of the sum == argmin of the mean distance to the rest
    medoid_pos = int(row_sums.argmin())
    return region_df.iloc[medoid_pos]


def pick_representative_shapes(df, dist_matrix, label_to_index, masks_dir, modality, n_regions, half_width=150, seed=42):
    '''
    K-means cluster df's embedding into n_regions (a visual grouping
    only), then for each region pick its MEDOID cell - the one with the
    lowest mean real CAJAL distance to every other cell in that same
    region (see pick_region_medoid), NOT the cell nearest the region's
    2D centroid - and crop its own shape out of its (condition, frame)'s
    extracted mask TIFF.

    Inputs:
        df:             must have: dim_0, dim_1, condition, frame, pixel_id
        dist_matrix:    (n, n) real CAJAL GW distance matrix for this
                        SAME modality (shared.cajal.embed.load_distance_matrix)
        label_to_index: from build_label_to_index(that matrix's labels)
        masks_dir:      an analysis's own config.MASKS_DIR
        modality:       'cell' or 'nuc' - selects which of the two mask files
                        extracted_mask_paths points at
        n_regions:      number of k-means clusters (= number of representative shapes)
        half_width:     see crop_cell_shape
        seed:           KMeans random_state, for reproducibility
    Outputs:
        df:     a copy of the input, plus a 'region' column
        shapes: one row per region, columns: region, condition, frame,
                pixel_id (the medoid cell's own identity), dim_0, dim_1
                (where that medoid cell sits in the embedding, for
                plot_embedding_by_region to mark), crop
    '''
    df = assign_kmeans_regions(df, n_regions, seed)

    rows = []
    for region in sorted(df['region'].unique()):
        subset = df[df['region'] == region]
        medoid = pick_region_medoid(subset, dist_matrix, label_to_index)

        cell_path, nuc_path = extracted_mask_paths(medoid['condition'], int(medoid['frame']), masks_dir)
        mask_path = cell_path if modality == 'cell' else nuc_path
        crop = crop_cell_shape(mask_path, int(medoid['pixel_id']), half_width)

        rows.append({
            'region': region, 'condition': medoid['condition'], 'frame': int(medoid['frame']),
            'pixel_id': int(medoid['pixel_id']), 'dim_0': medoid['dim_0'], 'dim_1': medoid['dim_1'],
            'crop': crop,
        })

    return df, pd.DataFrame(rows)


def plot_embedding_by_region(df, embedding_label, title, shapes=None):
    '''
    A scatter of df's embedding colored by region, with each region's
    representative (medoid) cell - the one whose shape
    plot_representative_shapes shows - marked with an X in that same
    color. The X marks where that real cell happens to land in the 2D
    projection; it was chosen on the real distance matrix, so it need
    not sit at the region's visual center.

    Inputs:
        df:              from pick_representative_shapes - must have:
                         dim_0, dim_1, region
        embedding_label: axis label text only, e.g. 'UMAP' or 'PHATE'
        title:           figure title
        shapes:          from pick_representative_shapes (needs region,
                         dim_0, dim_1) - if None, no X markers are drawn
    Outputs:
        fig: caller saves/closes this
    '''
    fig, ax = plt.subplots(figsize=(7, 6))

    for region, group in df.groupby('region'):
        color = REGION_COLORS[region % len(REGION_COLORS)]
        ax.scatter(group['dim_0'], group['dim_1'], s=3, color=color, alpha=0.4,
                   label=f'region {region} (n={len(group)})')
    if shapes is not None:
        for _, shape_row in shapes.iterrows():
            color = REGION_COLORS[int(shape_row['region']) % len(REGION_COLORS)]
            ax.scatter(shape_row['dim_0'], shape_row['dim_1'], s=200, color=color,
                       edgecolor='black', marker='X', zorder=3)

    ax.set_title(title)
    ax.set_xlabel(f'{embedding_label} 1')
    ax.set_ylabel(f'{embedding_label} 2')
    ax.legend(fontsize=8)

    fig.tight_layout()
    return fig


def plot_representative_shapes(shapes, title, n_regions):
    '''
    One row of each region's actual representative cell shape, bordered
    in that region's own color (the same colors plot_embedding_by_region
    marks that region's medoid cell with).

    ALWAYS renders exactly n_regions panels, the caller's own requested
    region count - NOT len(shapes) (how many regions actually got a
    representative shape). These are almost always equal (k-means
    relocates empty clusters during fitting, so an empty final region is
    not expected in practice), but deriving the image size from the
    REQUESTED count rather than the data keeps every export at the same,
    predictable size regardless: a region missing its own shape for any
    reason gets an empty "no cells in this region" placeholder panel
    instead of silently shrinking the whole figure.

    Inputs:
        shapes:    from pick_representative_shapes - may have fewer than
                  n_regions rows
        title:     figure title
        n_regions: the number of panels to render (the region count this
                  plot was actually clustered into - see
                  assign_kmeans_regions/pick_representative_shapes)
    Outputs:
        fig: caller saves/closes this
    '''
    fig, axes = plt.subplots(1, n_regions, figsize=(2.2 * n_regions, 2.6))
    if n_regions == 1:
        axes = [axes]

    shape_by_region = {row['region']: row for _, row in shapes.iterrows()}

    for region, ax in enumerate(axes):
        shape_row = shape_by_region.get(region)
        color = REGION_COLORS[region % len(REGION_COLORS)]

        if shape_row is not None:
            ax.imshow(shape_row['crop'] > 0, cmap='gray_r')
            ax.set_title(f"region {region}", color=color)
        else:
            ax.text(0.5, 0.5, 'no cells\nin this region', ha='center', va='center',
                     fontsize=8, color='grey', transform=ax.transAxes)
            ax.set_title(f"region {region}", color='grey')

        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(color if shape_row is not None else 'lightgrey')
            spine.set_linewidth(3)

    fig.suptitle(title)
    fig.tight_layout()
    return fig


def export_representative_shapes(df, dist_matrix, label_to_index, masks_dir, modality, n_regions, embedding_label, title, output_dir, file_prefix, half_width=150, seed=42):
    '''
    Full pipeline: cluster, pick each region's representative (medoid,
    on the real CAJAL distance matrix - see pick_region_medoid) shape, plot,
    and save - as two SEPARATE figures/files, not one combined plot (see
    plot_embedding_by_region and plot_representative_shapes):

    output_dir/{file_prefix}_embedding.png, output_dir/svgs/{file_prefix}_embedding.svg
    output_dir/{file_prefix}_shapes.png,    output_dir/svgs/{file_prefix}_shapes.svg

    Also displays both figures directly in the notebook's output, so you
    don't have to open the saved files just to see them.

    half_width is a crop size in pixels around each representative
    cell's own centroid - keep it the SAME across every region within
    one call (every region here always gets the one half_width passed
    in), but pick a SEPARATE, smaller value for 'nuc' than for 'cell'
    when calling this per modality: a nucleus is much smaller than its
    whole cell, so the same half_width that comfortably fits a cell
    crop leaves a nucleus shape too small to make out, surrounded by
    mostly empty padding.

    dist_matrix and label_to_index: see pick_representative_shapes - load
    the matrix once per modality and reuse it for both UMAP and PHATE
    (both are projections of that same matrix).

    Outputs:
        df: from pick_representative_shapes, for notebook inspection
    '''
    df, shapes = pick_representative_shapes(df, dist_matrix, label_to_index, masks_dir, modality, n_regions, half_width, seed)

    svg_dir = os.path.join(output_dir, 'svgs')
    os.makedirs(svg_dir, exist_ok=True)

    embedding_fig = plot_embedding_by_region(df, embedding_label, title, shapes)
    embedding_fig.savefig(os.path.join(output_dir, f'{file_prefix}_embedding.png'), dpi=200, bbox_inches='tight')
    embedding_fig.savefig(os.path.join(svg_dir, f'{file_prefix}_embedding.svg'), bbox_inches='tight')
    display(embedding_fig)
    plt.close(embedding_fig)

    shapes_fig = plot_representative_shapes(shapes, title, n_regions)
    shapes_fig.savefig(os.path.join(output_dir, f'{file_prefix}_shapes.png'), dpi=200, bbox_inches='tight')
    shapes_fig.savefig(os.path.join(svg_dir, f'{file_prefix}_shapes.svg'), bbox_inches='tight')
    display(shapes_fig)
    plt.close(shapes_fig)

    print(f"  Saved to {output_dir}")

    return df
