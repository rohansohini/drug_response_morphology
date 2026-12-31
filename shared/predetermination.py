import numpy as np
import pandas as pd
import tifffile
from scipy.spatial import cKDTree
from skimage.measure import regionprops_table
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

'''
Shared logic for analyses/03_vem_pretreatment's
02_predetermination_by_frame.ipynb: does a day-0 cell's pre-treatment
ancestor morphology (shared/ancestor_walk.py) predict its own eventual
fate, tested with a fresh per-frame classifier under lineage-grouped CV
(see this module's own functions below for exactly how), against three
baselines a real effect has to beat - not just chance.
'''


###### Lineage-grouped cross-validation - ONE fold assignment, reused at
#  every frame (see assign_lineage_folds's own docstring for why this
#  needs to be computed once up front rather than per frame)

def assign_lineage_folds(lin_ids: np.ndarray, labels: np.ndarray, n_splits: int, seed: int) -> dict:
    '''
    One fold (0..n_splits-1) per DISTINCT lineage (lin_id), computed ONCE
    from the full day-0 cohort (every day-0 cell that will ever be used
    at ANY frame) - every day-0 cell sharing a lin_id always gets the
    same fold, and the dict this returns never changes afterward.

    This is what makes "the same fold assignment at every frame" true by
    CONSTRUCTION rather than by convention: each frame's own classifier
    only ever looks up a cell's fold from this one fixed dict (see
    lineage_folds_for below) instead of calling a CV splitter fresh each
    time - a per-frame call would reshuffle fold membership for whatever
    lineages happen to be present at that frame (and a frame can lose a
    few lineages to tracking gaps - see shared/ancestor_walk.py - without
    the REST needing to move folds at all).

    Uses StratifiedGroupKFold (not plain GroupKFold) so dying/persisting
    class balance is kept roughly even across folds too, on top of
    grouping by lineage.

    Inputs:
        lin_ids: (n,) lin_id per day-0 cell in the FULL cohort (one row
                 per cell, not per lineage - a lineage with several day-0
                 cells repeats its own lin_id, which is fine:
                 StratifiedGroupKFold keeps every row of one group in the
                 same fold regardless of how many rows it has)
        labels:  (n,) each day-0 cell's own class (e.g. 1=dying,
                 0=persisting) - used only to balance folds by class,
                 never changes which fold a lineage ends up in beyond that
        n_splits, seed: StratifiedGroupKFold's own parameters
    Outputs:
        fold_by_lineage: {lin_id: fold}, one entry per distinct lin_id in lin_ids
    '''
    lin_ids = np.asarray(lin_ids)
    labels = np.asarray(labels)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    fold_by_lineage = {}
    for fold, (_, test_idx) in enumerate(splitter.split(np.zeros(len(lin_ids)), labels, groups=lin_ids)):
        for lin_id in np.unique(lin_ids[test_idx]):
            fold_by_lineage[lin_id] = fold
    return fold_by_lineage


def lineage_folds_for(lin_ids: np.ndarray, fold_by_lineage: dict) -> np.ndarray:
    '''
    Look up this (possibly frame-specific, possibly smaller) subset of
    day-0 cells' own fold, from the ONE fixed fold_by_lineage mapping
    assign_lineage_folds built for the whole cohort - never recomputes
    anything, so this is what actually keeps every frame's own fold
    assignment identical for every lineage they share (see
    tests/shared/test_predetermination.py's own test proving this).

    Inputs:
        lin_ids:         (n,) lin_id per day-0 cell in THIS subset (e.g.
                         one frame's own resolved cohort)
        fold_by_lineage: from assign_lineage_folds
    Outputs:
        folds: (n,) fold per row
    '''
    missing = set(np.unique(lin_ids)) - set(fold_by_lineage)
    assert not missing, (
        f"{len(missing)} lin_id(s) have no entry in fold_by_lineage (e.g. {sorted(missing)[:5]}) - "
        f"fold_by_lineage must be built from a cohort that covers every lineage ever passed in here"
    )
    return np.array([fold_by_lineage[lin_id] for lin_id in lin_ids])


###### Classifier + cross-validated AUC - one fresh classifier per frame,
#  reused identically for the real shape features and both deterministic
#  baselines (division-history, density) - only X (and, for the
#  shuffled-label null, y) ever changes between calls

def cross_validated_auc(X: np.ndarray, y: np.ndarray, folds: np.ndarray) -> float:
    '''
    Mean held-out AUC across every fold in `folds` - a fresh
    StandardScaler + class_weight='balanced' LogisticRegression fit on
    each fold's own training split (scaling fit on the TRAINING split
    only, never on the held-out fold, so no held-out information leaks
    into the fitted scaler itself).

    class_weight='balanced' (not manual downsampling) rebalances the
    LOSS the classifier is fit against; AUC itself is already insensitive
    to class balance (ranks predictions against each other, not against a
    fixed decision threshold), so this only helps the classifier's own
    fit, not the metric.

    A fold with only one class on either side of the split can't fit/
    score a 2-class AUC - skipped (not an error): with 5 folds, this is
    expected to be rare, and the rest of the folds still produce a usable
    mean.

    Inputs:
        X:     (n, n_features) - a frame's own real shape features, or a
               single derived baseline feature reshaped to (n, 1)
        y:     (n,) binary labels (e.g. 1=dying, 0=persisting) - the
               REAL labels for the real/baseline feature curves, or one
               lineage-structure-preserving permutation's relabeling (see
               permute_lineage_label_sets) for the shuffled-label null
        folds: (n,) from lineage_folds_for - same fold per lineage at
               every frame this is called for
    Outputs:
        mean_auc: float, mean AUC across every usable fold
    '''
    y = np.asarray(y)
    fold_aucs = []
    for fold in np.unique(folds):
        train, test = folds != fold, folds == fold
        if len(np.unique(y[train])) < 2 or len(np.unique(y[test])) < 2:
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=1000))
        clf.fit(X[train], y[train])
        probs = clf.predict_proba(X[test])[:, 1]
        fold_aucs.append(roc_auc_score(y[test], probs))

    assert fold_aucs, (
        "no fold had both classes present in both its train and test split - check class balance "
        "and the number of folds (n_splits) against how few day-0 cells/lineages are available"
    )
    return float(np.mean(fold_aucs))


###### Lineage-structure-preserving permutation null (the shuffled-label
#  null's own, deliberately NOT-per-cell, permutation scheme)

def permute_lineage_label_sets(labels: np.ndarray, lin_ids: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    '''
    The shuffled-label null's one permutation step: reassign which
    FOUNDING LINEAGE (lin_id) gets which lineage's own whole label SET,
    never which individual cell gets which individual label.

    Concretely: group this cohort's day-0 cells by lin_id, bucket those
    lineages by their own SIZE (how many day-0 cells of THIS cohort they
    have), then within each size bucket draw one random permutation of
    "which lineage's label set goes to which lineage" (a lineage can only
    ever trade with another lineage of the exact same size) - every
    recipient lineage's day-0 cells end up with the exact set of labels
    (as a block) some donor lineage of the same size originally had,
    preserving:
      - each lineage's own day-0-cell COUNT (a 3-cell lineage is still a
        3-cell lineage after permuting, just possibly under a mix of
        labels copied wholesale from a different 3-cell lineage)
      - the overall label composition across the whole cohort (every
        label used by some donor lineage is used by exactly one recipient
        lineage afterward - a permutation, not a resample)
      - WITHIN-lineage label correlation: two day-0 cells that are real
        siblings/cousins (same lin_id) always move together as a pair to
        whatever lineage receives their shared lin_id's label set - they
        can never be split into two different recipient lineages the way
        an independent per-cell shuffle would do

    A naive per-cell shuffle (reassign each day-0 cell's own label
    independently, ignoring lin_id) would instead destroy exactly that
    within-lineage correlation - every real lineage's day-0 cells are
    correlated with each other to begin with (shared pre-day0 ancestry,
    shared local environment), so an independent per-cell null makes the
    REAL distribution look artificially different from a null that
    itself has none of that structure, which is the wrong comparison (see
    this module's own module docstring, and the review this design went
    through). Permuting whole lineages' label sets keeps that correlation
    intact in the null too, exactly as it is in the real data - the null
    only ever scrambles WHICH lineage a given label-set pattern belongs
    to, never the pattern itself.

    Inputs:
        labels:  (n,) this cohort's own real labels, one per day-0 cell
        lin_ids: (n,) this cohort's own lin_id, one per day-0 cell (same
                 row order as labels)
        rng:     numpy Generator - draws one random permutation per size
                 bucket
    Outputs:
        shuffled: (n,) same shape/dtype as labels, same row order as the
                  input - a lineage-block-permuted relabeling
    '''
    labels = np.asarray(labels)
    lin_ids = np.asarray(lin_ids)
    shuffled = np.empty_like(labels)

    positions_by_lineage: dict = {}
    for i, lin_id in enumerate(lin_ids):
        positions_by_lineage.setdefault(lin_id, []).append(i)

    lineages_by_size: dict = {}
    for lin_id, positions in positions_by_lineage.items():
        lineages_by_size.setdefault(len(positions), []).append(lin_id)

    for lineages in lineages_by_size.values():
        order = rng.permutation(len(lineages))   # order[i] = which lineage (index into `lineages`) donates to lineages[i]
        for recipient_lin_id, donor_idx in zip(lineages, order):
            donor_lin_id = lineages[donor_idx]
            donor_positions = positions_by_lineage[donor_lin_id]
            recipient_positions = positions_by_lineage[recipient_lin_id]
            for donor_pos, recipient_pos in zip(donor_positions, recipient_positions):
                shuffled[recipient_pos] = labels[donor_pos]

    return shuffled


###### Density baseline - local crowding around an ancestor cell, read
#  directly off the same combined mask TIFF shared/shape_features.py's
#  own regionprops_table extraction reads (metadata CSVs don't carry
#  x_coord/y_coord through to {drug}_metadata.csv - only the raw,
#  not-yet-joined per-drug track tables do - so this re-derives each
#  cell's centroid straight from the mask, rather than depending on a
#  column that isn't actually there by the time this analysis's own
#  {drug}_metadata.csv is read)

def local_density_feature(mask_path: str, modality: str, pixel_ids: list[int], radius: float) -> dict:
    '''
    For each of pixel_ids, how many OTHER labeled regions on the same
    layer of this one frame's combined mask TIFF have a centroid within
    `radius` pixels of it - a simple, cheap crowding proxy: everyone
    else nearby at that same frame, not just this analysis's own ancestor
    cohort (a day-0 cell's ancestor is crowded or not by the WHOLE
    population imaged at that frame, not just the handful of other
    ancestors this analysis happens to also be tracking).

    Inputs:
        mask_path: path to a combined {drug}_frame_XX_mask.tiff (see
                   shared.cajal.extract_masks.combined_mask_path) - same
                   file shared.shape_features.extract_frame_shape_features
                   reads, just for its centroids here instead of its
                   area/eccentricity/solidity
        modality:  'cell' or 'nuc' - which of the TIFF's two layers to use
                   (layer 0 = cell, layer 1 = nuc, same convention as
                   shared/shape_features.py)
        pixel_ids: which labels (of possibly many more in this frame) to
                   actually return a count for
        radius:    neighbor radius, in pixels
    Outputs:
        {pixel_id: neighbor_count} - only for pixel_ids that are actually
        present as a labeled region in this frame's mask (a pixel_id
        whose own mask failed - see process_imaging_data's build_masks.py
        - simply isn't a key in the result, same "excluded, not
        fabricated" handling as shared/ancestor_walk.py's own tracking
        gaps)
    '''
    assert modality in ('cell', 'nuc'), f"modality must be 'cell' or 'nuc', got {modality!r}"
    layer_idx = 0 if modality == 'cell' else 1

    combined = tifffile.imread(mask_path)
    assert combined.ndim == 3 and combined.shape[0] == 2, (
        f"{mask_path}: expected a combined 2-layer (cell, nuc) mask TIFF, got shape {combined.shape}"
    )
    layer = combined[layer_idx]

    props = regionprops_table(layer, properties=['label', 'centroid'])
    if len(props['label']) == 0:
        return {}

    labels = props['label']
    centroids = np.column_stack([props['centroid-0'], props['centroid-1']])

    # radius-neighbor counts for EVERY labeled region in the frame at
    # once (cKDTree.query_ball_tree against itself), not just the
    # requested pixel_ids - crowding around a cell depends on the whole
    # frame's own population, not only the subset this analysis happens
    # to ask about
    tree = cKDTree(centroids)
    neighbor_lists = tree.query_ball_tree(tree, r=radius)
    # query_ball_tree includes each point itself - subtract 1 so a
    # labeled region is never counted as its own neighbor
    counts_by_label = {int(label): len(neighbors) - 1 for label, neighbors in zip(labels, neighbor_lists)}

    return {pixel_id: counts_by_label[pixel_id] for pixel_id in pixel_ids if pixel_id in counts_by_label}
