import re
import os
import time

import numpy as np
import umap
import phate

import cajal.utilities


def _needs_recompute(out_path: str, dist_csv: str) -> bool:
    '''
    Whether a cached embedding at out_path needs to be (re)fit: it doesn't
    exist yet, or the distance-matrix CSV it was fit from has been modified
    more recently than it (e.g. run_cajal recomputed the distance matrix
    because extract_masks re-extracted a frame after the upstream cell
    selection changed). Same mtime-based rule as
    shared.cajal.run_cajal.needs_recompute, but for a single input FILE
    rather than a directory - and defined here rather than imported, since
    run_cajal pulls in the heavy cajal.sample_seg/cajal.qgw modules at
    import time, which embedding/plotting code shouldn't need.

    A bare exists-check would keep silently reusing an embedding fit on an
    OLD distance matrix, so its labels/coordinates would no longer match the
    current CAJAL output.

    Inputs:
        out_path: the cached .npz embedding
        dist_csv: the distance-matrix CSV it is fit from
    Outputs:
        True if out_path is missing or older than dist_csv
    '''
    if not os.path.exists(out_path):
        return True
    return os.path.getmtime(dist_csv) > os.path.getmtime(out_path)


def reformat_name(name: str) -> str:
    '''
    Reformat a CAJAL point name from
    '{condition}_frame_{frame}_{cell|nuc}_mask_sampled_{pixel_id}'
    to '{condition}_frame_{frame}_pixel_{pixel_id}'.

    Inputs:
        name: raw point name from read_gw_dists
    Outputs:
        reformatted name
    '''
    match = re.match(r'(.+_frame_\d+)_(?:cell|nuc)_mask_sampled_(\d+)', name)
    condition_frame, pixel_id = match.groups()
    return f'{condition_frame}_pixel_{pixel_id}'


def load_distance_matrix(dist_csv: str) -> tuple[list[str], np.ndarray]:
    '''
    Load a CAJAL quantized-GW distance matrix and its point labels from disk.
    Used by get_umap_embedding/get_phate_embedding (which fit an embedding
    for plotting) and by anything that needs the distance matrix itself
    for quantitative work
    (e.g. PERMANOVA/PERMDISP, which must NOT operate on the UMAP projection -
    UMAP distorts distances, so it's the wrong representation for anything
    quantitative).

    Inputs:
        dist_csv: path to a *_qgw_*_dists.csv file (cell or nuc), covering
                  every selected cell from every condition together (so
                  distances are directly comparable across conditions)
    Outputs:
        labels:      list of node identifiers '{condition}_frame_{frame}_pixel_{pixel_id}'
        dist_matrix: (n_nodes, n_nodes) symmetric GW distance matrix, same
                     row/col order as labels
    '''
    print("  Loading distance matrix...")
    t0 = time.time()
    names, dist_dict = cajal.utilities.read_gw_dists(dist_csv, header=True)
    dist_matrix = cajal.utilities.dist_mat_of_dict(dist_dict, names)
    labels = [reformat_name(n) for n in names]
    print(f"  Loaded {len(labels)} points ({time.time() - t0:.1f}s)")
    return labels, dist_matrix


def get_umap_embedding(dist_csv: str, out_path: str, seed: int = 42) -> tuple[list[str], np.ndarray]:
    '''
    Fit a 2D UMAP directly on a CAJAL quantized-GW distance matrix.
    Skips computation if the output file already exists AND is newer than
    dist_csv; a cached embedding older than its distance matrix is refit.

    Inputs:
        dist_csv: path to a *_qgw_*_dists.csv file (cell or nuc), covering
                  every selected cell from every condition together (so
                  distances are directly comparable across conditions)
        out_path: path to save the .npz output
        seed:     UMAP random state, for reproducibility
    Outputs:
        labels:    list of node identifiers '{condition}_frame_{frame}_pixel_{pixel_id}'
        embedding: (n_nodes, 2) UMAP coordinates, same row order as labels
    '''
    if not _needs_recompute(out_path, dist_csv):
        print(f"  Skipping UMAP: {out_path} already exists and is newer than {dist_csv}")
        data = np.load(out_path, allow_pickle=True)
        return list(data['labels']), data['embedding']

    labels, dist_matrix = load_distance_matrix(dist_csv)

    print("  Fitting UMAP (precomputed distance)...")
    t0 = time.time()
    reducer   = umap.UMAP(n_components=2, metric='precomputed', random_state=seed)
    embedding = reducer.fit_transform(dist_matrix)
    print(f"  UMAP done ({time.time() - t0:.1f}s)")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path, labels=np.array(labels), embedding=embedding)
    print(f"  Saved embedding to {out_path}")

    return labels, embedding


def get_phate_embedding(dist_csv: str, out_path: str, seed: int = 42) -> tuple[list[str], np.ndarray]:
    '''
    Fit a 2D PHATE embedding directly on a CAJAL quantized-GW distance matrix.
    Skips computation if the output file already exists AND is newer than
    dist_csv; a cached embedding older than its distance matrix is refit.

    Inputs:
        dist_csv: path to a *_qgw_*_dists.csv file (cell or nuc), covering
                  every selected cell from every condition together (so
                  distances are directly comparable across conditions)
        out_path: path to save the .npz output
        seed:     PHATE random state, for reproducibility
    Outputs:
        labels:    list of node identifiers '{condition}_frame_{frame}_pixel_{pixel_id}'
        embedding: (n_nodes, 2) PHATE coordinates, same row order as labels
    '''
    if not _needs_recompute(out_path, dist_csv):
        print(f"  Skipping PHATE: {out_path} already exists and is newer than {dist_csv}")
        data = np.load(out_path, allow_pickle=True)
        return list(data['labels']), data['embedding']

    labels, dist_matrix = load_distance_matrix(dist_csv)

    print("  Fitting PHATE (precomputed distance)...")
    t0 = time.time()
    # knn_dist='precomputed_distance' (rather than the ambiguous
    # 'precomputed') because PHATE would otherwise try to auto-detect
    # distance vs. affinity from whether the diagonal is all-zero - our GW
    # distance matrix already is, so being explicit skips that guess.
    # knn=10 (default is 5) - our quantized GW distances have exact-zero
    # ties between similarly-shaped cells often enough, at this many
    # cells, that knn=5 was splitting the neighbor graph into several
    # disconnected components (PHATE's own "Graph is disconnected"
    # warning) - a wider neighborhood makes a single connected graph
    # much more likely, at the cost of slightly blurring the finest local
    # structure.
    reducer   = phate.PHATE(n_components=2, knn=10, knn_dist='precomputed_distance', random_state=seed, verbose=0)
    embedding = reducer.fit_transform(dist_matrix)
    print(f"  PHATE done ({time.time() - t0:.1f}s)")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path, labels=np.array(labels), embedding=embedding)
    print(f"  Saved embedding to {out_path}")

    return labels, embedding
