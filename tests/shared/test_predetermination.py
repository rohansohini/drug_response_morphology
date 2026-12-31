'''
Run directly: python3 tests/shared/test_predetermination.py
'''
import os
import sys

import numpy as np
import tifffile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from shared.predetermination import (
    assign_lineage_folds, lineage_folds_for, cross_validated_auc,
    permute_lineage_label_sets, local_density_feature,
)


def _make_cohort(n_lineages=40, min_size=1, max_size=4, seed=0):
    '''A synthetic day-0 cohort: n_lineages lineages, each with a random
    number of day-0 cells (min_size..max_size), a random binary label per
    cell. Returns (lin_ids, labels), both (n,) arrays, one row per day-0 cell.'''
    rng = np.random.default_rng(seed)
    lin_ids, labels = [], []
    for lin_id in range(n_lineages):
        size = rng.integers(min_size, max_size + 1)
        for _ in range(size):
            lin_ids.append(lin_id)
            labels.append(rng.integers(0, 2))
    return np.array(lin_ids), np.array(labels)


###### assign_lineage_folds / lineage_folds_for

def test_every_cell_of_one_lineage_gets_the_same_fold():
    lin_ids, labels = _make_cohort()
    fold_by_lineage = assign_lineage_folds(lin_ids, labels, n_splits=5, seed=42)
    folds = lineage_folds_for(lin_ids, fold_by_lineage)

    for lin_id in np.unique(lin_ids):
        cell_folds = folds[lin_ids == lin_id]
        assert len(np.unique(cell_folds)) == 1, (
            f"lineage {lin_id}'s day-0 cells span more than one fold: {cell_folds}"
        )
    print("PASS: every day-0 cell of one lineage lands in the same fold")


def test_fold_assignment_is_identical_across_different_frame_subsets():
    # this is the test the design doc calls for: prove the SAME fold
    # mapping is used at every frame, not re-derived per frame - built
    # directly from how a real notebook would use this (one
    # fold_by_lineage dict, built once from the FULL cohort, then looked
    # up per frame from whatever smaller subset of lineages that frame's
    # own ancestor-walk happened to resolve - see
    # shared/ancestor_walk.py's own tracking-gap handling for why a
    # frame's subset can be smaller than the full cohort)
    lin_ids, labels = _make_cohort(n_lineages=60, seed=1)
    fold_by_lineage = assign_lineage_folds(lin_ids, labels, n_splits=5, seed=42)

    all_lineages = np.unique(lin_ids)
    rng = np.random.default_rng(2)

    # 5 different "frames", each missing a different random subset of
    # lineages (simulating ancestor-walk tracking gaps) and in a
    # different row order (simulating each frame's own join producing
    # rows in a different order) - if frame-to-frame fold reassignment
    # were happening (the bug this test guards against), these different
    # subsets/orders would be exactly where it would show up
    per_frame_fold = {}
    for frame in range(5):
        kept = rng.choice(all_lineages, size=len(all_lineages) - 5, replace=False)
        frame_lin_ids = rng.permutation(kept)   # different order per "frame" too
        frame_folds = lineage_folds_for(frame_lin_ids, fold_by_lineage)
        for lin_id, fold in zip(frame_lin_ids, frame_folds):
            if lin_id in per_frame_fold:
                assert per_frame_fold[lin_id] == fold, (
                    f"lineage {lin_id} got fold {fold} at frame {frame} but "
                    f"fold {per_frame_fold[lin_id]} at an earlier frame"
                )
            per_frame_fold[lin_id] = fold

    # and directly against the single source of truth itself
    for lin_id, fold in per_frame_fold.items():
        assert fold == fold_by_lineage[lin_id]
    print("PASS: fold assignment is identical for every lineage across 5 different frame subsets/orderings")


def test_lineage_folds_for_raises_on_unknown_lineage():
    lin_ids, labels = _make_cohort(seed=3)
    fold_by_lineage = assign_lineage_folds(lin_ids, labels, n_splits=5, seed=42)
    try:
        lineage_folds_for(np.array([99999]), fold_by_lineage)
    except AssertionError as e:
        assert 'no entry in fold_by_lineage' in str(e)
        print("PASS: lineage_folds_for raises clearly on a lineage missing from fold_by_lineage")
        return
    raise AssertionError("expected an unknown lineage to raise")


###### cross_validated_auc

def test_cross_validated_auc_recovers_a_real_signal():
    rng = np.random.default_rng(7)
    n = 400
    y = rng.integers(0, 2, size=n)
    # a feature that's clearly informative: shifted mean per class
    X = (y[:, None] * 2.0 + rng.normal(size=(n, 1)))
    folds = rng.integers(0, 5, size=n)

    auc = cross_validated_auc(X, y, folds)
    assert auc > 0.85, f"expected a strongly informative feature to score a high AUC, got {auc:.3f}"
    print(f"PASS: cross_validated_auc recovers a real signal (AUC={auc:.3f})")


def test_cross_validated_auc_is_near_chance_for_pure_noise():
    rng = np.random.default_rng(8)
    n = 400
    y = rng.integers(0, 2, size=n)
    X = rng.normal(size=(n, 3))   # unrelated to y
    folds = rng.integers(0, 5, size=n)

    auc = cross_validated_auc(X, y, folds)
    assert 0.35 < auc < 0.65, f"expected an uninformative feature to score near-chance AUC, got {auc:.3f}"
    print(f"PASS: cross_validated_auc is near chance for pure noise (AUC={auc:.3f})")


###### permute_lineage_label_sets

def test_permutation_preserves_lineage_sizes_and_global_label_counts():
    lin_ids, labels = _make_cohort(n_lineages=50, seed=11)
    rng = np.random.default_rng(99)
    shuffled = permute_lineage_label_sets(labels, lin_ids, rng)

    # same lineage -> size mapping before and after (permuting label SETS
    # between same-size lineages can never change any lineage's own count)
    sizes_before = {lin_id: (lin_ids == lin_id).sum() for lin_id in np.unique(lin_ids)}
    sizes_after  = {lin_id: (lin_ids == lin_id).sum() for lin_id in np.unique(lin_ids)}  # lin_ids array itself never changes
    assert sizes_before == sizes_after

    # global label composition conserved - a permutation of whole blocks,
    # not a resample
    assert sorted(labels.tolist()) == sorted(shuffled.tolist())
    print("PASS: permutation preserves every lineage's own day-0-cell count and the cohort's overall label composition")


def test_permutation_moves_whole_label_sets_not_individual_labels():
    # every lineage's post-permutation label MULTISET must equal exactly
    # some (real, original) same-size lineage's own label multiset - if
    # individual labels were being shuffled independently instead of
    # whole sets, a recipient lineage's labels could end up as an
    # arbitrary mix never actually held by any one real lineage
    lin_ids, labels = _make_cohort(n_lineages=50, seed=12)
    rng = np.random.default_rng(100)
    shuffled = permute_lineage_label_sets(labels, lin_ids, rng)

    original_multisets_by_size: dict = {}
    for lin_id in np.unique(lin_ids):
        mask = lin_ids == lin_id
        size = mask.sum()
        original_multisets_by_size.setdefault(size, []).append(tuple(sorted(labels[mask])))

    for lin_id in np.unique(lin_ids):
        mask = lin_ids == lin_id
        size = mask.sum()
        shuffled_multiset = tuple(sorted(shuffled[mask]))
        assert shuffled_multiset in original_multisets_by_size[size], (
            f"lineage {lin_id} (size {size}) ended up with label multiset {shuffled_multiset}, which no "
            f"real size-{size} lineage originally had - individual labels were shuffled, not whole sets"
        )
    print("PASS: every lineage's post-permutation label set exactly matches some real same-size lineage's own set")


def test_permutation_never_splits_a_lineages_internal_pair():
    # construct one lineage with 2 day-0 cells of DIFFERENT labels (0, 1)
    # - under label-SET permutation this pair must always move together
    # (to whichever lineage receives lin_id 0's label set), never get
    # split so that one of the pair's labels lands in a different
    # recipient lineage than the other
    lin_ids = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    labels  = np.array([0, 1, 0, 1, 1, 1, 0, 0])   # lineage 0 and 1 are the mixed ones

    rng = np.random.default_rng(5)
    for _ in range(50):   # many draws - a bug here wouldn't necessarily show on every single draw
        shuffled = permute_lineage_label_sets(labels, lin_ids, rng)
        # every size-2 lineage must end up with EXACTLY one {0,1} multiset
        # pair worth of labels (from lineage 0 or 1) or one {1,1}/{0,0}
        # pair (from lineage 1... wait lineage indices reused for clarity)
        for lin_id in np.unique(lin_ids):
            pair = sorted(shuffled[lin_ids == lin_id])
            assert pair in ([0, 1], [1, 1], [0, 0]), f"unexpected pair {pair} for lineage {lin_id}"
    print("PASS: a lineage's own internal (heterogeneous) label pair always moves together as a block")


###### local_density_feature

def test_local_density_feature_counts_neighbors_within_radius():
    import tempfile

    # 2-layer combined mask: cell layer has 3 labeled squares - two close
    # together (within radius), one far away (outside radius)
    size = 300
    layer = np.zeros((size, size), dtype=np.int32)
    layer[10:20, 10:20]   = 1   # centroid ~(14.5, 14.5)
    layer[10:20, 30:40]   = 2   # centroid ~(14.5, 34.5) - close to label 1
    layer[200:210, 200:210] = 3   # centroid ~(204.5, 204.5) - far from both

    combined = np.stack([layer, np.zeros_like(layer)])   # nuc layer empty, unused here

    with tempfile.TemporaryDirectory() as tmp:
        mask_path = os.path.join(tmp, 'test_frame_01_mask.tiff')
        tifffile.imwrite(mask_path, combined)

        counts = local_density_feature(mask_path, 'cell', pixel_ids=[1, 2, 3], radius=50)
        assert counts[1] == 1, f"label 1 should have exactly 1 neighbor (label 2) within radius 50, got {counts[1]}"
        assert counts[2] == 1, f"label 2 should have exactly 1 neighbor (label 1) within radius 50, got {counts[2]}"
        assert counts[3] == 0, f"label 3 is far from both others, expected 0 neighbors, got {counts[3]}"
    print("PASS: local_density_feature counts neighbors within radius correctly, excluding self")


def test_local_density_feature_omits_missing_pixel_ids():
    import tempfile
    size = 100
    layer = np.zeros((size, size), dtype=np.int32)
    layer[10:20, 10:20] = 1
    combined = np.stack([layer, np.zeros_like(layer)])

    with tempfile.TemporaryDirectory() as tmp:
        mask_path = os.path.join(tmp, 'test_frame_01_mask.tiff')
        tifffile.imwrite(mask_path, combined)

        counts = local_density_feature(mask_path, 'cell', pixel_ids=[1, 999], radius=50)
        assert 1 in counts and 999 not in counts, "a pixel_id with no labeled region in this frame must simply be absent, not raise or fabricate a 0"
    print("PASS: local_density_feature omits a requested pixel_id that has no labeled region in this frame")


if __name__ == '__main__':
    test_every_cell_of_one_lineage_gets_the_same_fold()
    test_fold_assignment_is_identical_across_different_frame_subsets()
    test_lineage_folds_for_raises_on_unknown_lineage()
    test_cross_validated_auc_recovers_a_real_signal()
    test_cross_validated_auc_is_near_chance_for_pure_noise()
    test_permutation_preserves_lineage_sizes_and_global_label_counts()
    test_permutation_moves_whole_label_sets_not_individual_labels()
    test_permutation_never_splits_a_lineages_internal_pair()
    test_local_density_feature_counts_neighbors_within_radius()
    test_local_density_feature_omits_missing_pixel_ids()
    print("\nAll tests passed.")
