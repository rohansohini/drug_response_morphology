'''
Run directly: python3 tests/shared/test_embed.py
'''
import os
import tempfile
import sys
import types

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

# cajal itself needs a full conda environment and won't install in a bare
# sandbox - stub it out so embed.py's top-level `import cajal.utilities`
# succeeds, then override the specific functions each test needs.
_fake_cajal = types.ModuleType('cajal')
_fake_cajal.utilities = types.ModuleType('cajal.utilities')
sys.modules['cajal'] = _fake_cajal
sys.modules['cajal.utilities'] = _fake_cajal.utilities

from shared.cajal.embed import reformat_name, get_umap_embedding, get_phate_embedding
import shared.cajal.embed as embed_module


def _write_cache_and_input(out_path, dist_csv, labels, embedding, input_is_newer):
    '''
    Write a cached .npz embedding and a placeholder distance-matrix CSV,
    then set their mtimes explicitly (1 hour apart) so the test doesn't
    depend on filesystem timestamp resolution.
    '''
    np.savez(out_path, labels=labels, embedding=embedding)
    with open(dist_csv, 'w') as f:
        f.write('placeholder\n')
    old, new = 1_700_000_000, 1_700_003_600
    cache_t, input_t = (old, new) if input_is_newer else (new, old)
    os.utime(out_path, (cache_t, cache_t))
    os.utime(dist_csv, (input_t, input_t))


class _forbid_refit:
    '''Context manager: any attempt to load the distance matrix fails the test.'''
    class _Raiser:
        @staticmethod
        def read_gw_dists(path, header=True):
            raise AssertionError(f"cached embedding should have been reused, but {path} was read")
        @staticmethod
        def dist_mat_of_dict(d, names_):
            raise AssertionError("cached embedding should have been reused")

    def __enter__(self):
        self._orig = embed_module.cajal.utilities
        embed_module.cajal.utilities = self._Raiser()
    def __exit__(self, *exc):
        embed_module.cajal.utilities = self._orig
        return False


def _two_cluster_utilities(n=40):
    '''Fake cajal.utilities returning a small two-cluster distance matrix.'''
    rng = np.random.default_rng(0)
    names = (
        [f'A1_1uM_vem_frame_01_cell_mask_sampled_{i}' for i in range(n // 2)] +
        [f'naive_frame_01_cell_mask_sampled_{i}' for i in range(n // 2, n)]
    )
    points = np.vstack([
        rng.normal(loc=[0, 0], scale=0.3, size=(n // 2, 2)),
        rng.normal(loc=[10, 10], scale=0.3, size=(n // 2, 2)),
    ])
    dist_matrix = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)

    class FakeUtilities:
        calls = 0
        @staticmethod
        def read_gw_dists(path, header=True):
            FakeUtilities.calls += 1
            return names, {}
        @staticmethod
        def dist_mat_of_dict(d, names_):
            return dist_matrix
    return FakeUtilities, [reformat_name(nm) for nm in names]


def _check_stale_cache_is_refit(fn, method):
    # a cached embedding fit on an OLD distance matrix (here: 2 placeholder
    # points) must not be reused once the distance matrix is rewritten
    tmp_path = tempfile.mkdtemp()
    out_path = os.path.join(tmp_path, f'stale_{method}.npz')
    dist_csv = os.path.join(tmp_path, 'dists.csv')
    stale_labels    = np.array(['naive_frame_01_pixel_1', 'A1_1uM_vem_frame_01_pixel_2'])
    stale_embedding = np.array([[0.1, 0.2], [0.3, 0.4]])
    _write_cache_and_input(out_path, dist_csv, stale_labels, stale_embedding, input_is_newer=True)

    FakeUtilities, expected_labels = _two_cluster_utilities()
    original_utilities = embed_module.cajal.utilities
    embed_module.cajal.utilities = FakeUtilities
    try:
        labels, embedding = fn(dist_csv, out_path, seed=42)
    finally:
        embed_module.cajal.utilities = original_utilities

    assert FakeUtilities.calls == 1, "expected the newer distance matrix to be re-read"
    assert list(labels) == expected_labels, "expected labels from the NEW distance matrix, not the stale cache"
    assert embedding.shape == (len(expected_labels), 2)
    assert os.path.getmtime(out_path) > os.path.getmtime(dist_csv), "expected the refit to overwrite the stale cache"
    reloaded = np.load(out_path, allow_pickle=True)
    assert list(reloaded['labels']) == expected_labels

    print(f"PASS: {fn.__name__} refits (does not reuse) a cached {method} older than its distance matrix")


def test_get_umap_embedding_refits_if_dist_csv_is_newer_than_output():
    _check_stale_cache_is_refit(get_umap_embedding, 'UMAP')


def test_get_phate_embedding_refits_if_dist_csv_is_newer_than_output():
    _check_stale_cache_is_refit(get_phate_embedding, 'PHATE')


def test_reformat_name_handles_underscores_in_condition_name():
    # condition names like 'A1_1uM_vem' contain underscores themselves -
    # the regex must still split at the LAST '_frame_' boundary correctly
    cases = {
        'naive_frame_03_cell_mask_sampled_1234':       'naive_frame_03_pixel_1234',
        'A1_1uM_vem_frame_12_nuc_mask_sampled_9':       'A1_1uM_vem_frame_12_pixel_9',
        'A1_1uM_vem_frame_02_cell_mask_sampled_555':    'A1_1uM_vem_frame_02_pixel_555',
    }
    for raw, expected in cases.items():
        actual = reformat_name(raw)
        assert actual == expected, f"{raw!r} -> {actual!r}, expected {expected!r}"

    print("PASS: reformat_name correctly handles condition names containing underscores")


def test_get_umap_embedding_skips_if_output_is_newer_than_dist_csv():
    tmp_path = os.path.join(tempfile.mkdtemp(), 'embed_test')
    os.makedirs(tmp_path, exist_ok=True)
    out_path = os.path.join(tmp_path, 'fake_umap.npz')

    fake_labels = np.array(['naive_frame_01_pixel_1', 'A1_1uM_vem_frame_01_pixel_2'])
    fake_embedding = np.array([[0.1, 0.2], [0.3, 0.4]])
    dist_csv = os.path.join(tmp_path, 'dists.csv')
    _write_cache_and_input(out_path, dist_csv, fake_labels, fake_embedding, input_is_newer=False)

    # cache is newer than its distance matrix - must be reused, so the
    # (garbage) CSV contents are never read; cajal.utilities is stubbed to
    # raise if a refit is attempted anyway
    with _forbid_refit():
        labels, embedding = get_umap_embedding(dist_csv, out_path, seed=42)

    assert list(labels) == list(fake_labels)
    assert np.allclose(embedding, fake_embedding)

    print("PASS: get_umap_embedding reuses a cached embedding newer than its distance matrix")


def test_get_umap_embedding_fits_umap_on_precomputed_distances():
    tmp_path = os.path.join(tempfile.mkdtemp(), 'embed_test2')
    os.makedirs(tmp_path, exist_ok=True)
    out_path = os.path.join(tmp_path, 'umap.npz')
    if os.path.exists(out_path):
        os.remove(out_path)

    # monkeypatch cajal.utilities.read_gw_dists/dist_mat_of_dict to avoid
    # needing a real CAJAL distance CSV - synthesize a small, valid
    # precomputed distance matrix (symmetric, zero diagonal) for two
    # well-separated clusters, so we can sanity-check UMAP actually ran
    rng = np.random.default_rng(0)
    n = 40
    names = (
        [f'A1_1uM_vem_frame_01_cell_mask_sampled_{i}' for i in range(n // 2)] +
        [f'naive_frame_01_cell_mask_sampled_{i}' for i in range(n // 2, n)]
    )
    points = np.vstack([
        rng.normal(loc=[0, 0], scale=0.3, size=(n // 2, 2)),
        rng.normal(loc=[10, 10], scale=0.3, size=(n // 2, 2)),
    ])
    dist_matrix = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    dist_dict = {(names[i], names[j]): dist_matrix[i, j] for i in range(n) for j in range(n) if i != j}

    class FakeUtilities:
        @staticmethod
        def read_gw_dists(path, header=True):
            return names, dist_dict
        @staticmethod
        def dist_mat_of_dict(d, names_):
            return dist_matrix

    original_utilities = embed_module.cajal.utilities
    embed_module.cajal.utilities = FakeUtilities()
    try:
        labels, embedding = get_umap_embedding('/fake/dist.csv', out_path, seed=42)
    finally:
        embed_module.cajal.utilities = original_utilities

    assert len(labels) == n
    assert embedding.shape == (n, 2)
    assert os.path.exists(out_path)
    # the two well-separated input clusters should still be separated in the UMAP output
    from scipy.spatial.distance import pdist, squareform
    umap_dist = squareform(pdist(embedding))
    within_a  = umap_dist[:n//2, :n//2][np.triu_indices(n//2, k=1)].mean()
    between   = umap_dist[:n//2, n//2:].mean()
    assert between > within_a, "expected the two input clusters to remain separated in the UMAP embedding"

    print("PASS: get_umap_embedding fits UMAP on a precomputed distance matrix and preserves cluster separation")


def test_get_phate_embedding_skips_if_output_is_newer_than_dist_csv():
    tmp_path = os.path.join(tempfile.mkdtemp(), 'embed_test_phate')
    os.makedirs(tmp_path, exist_ok=True)
    out_path = os.path.join(tmp_path, 'fake_phate.npz')

    fake_labels = np.array(['naive_frame_01_pixel_1', 'A1_1uM_vem_frame_01_pixel_2'])
    fake_embedding = np.array([[0.1, 0.2], [0.3, 0.4]])
    dist_csv = os.path.join(tmp_path, 'dists.csv')
    _write_cache_and_input(out_path, dist_csv, fake_labels, fake_embedding, input_is_newer=False)

    # cache is newer than its distance matrix - must be reused, so the
    # (garbage) CSV contents are never read; cajal.utilities is stubbed to
    # raise if a refit is attempted anyway
    with _forbid_refit():
        labels, embedding = get_phate_embedding(dist_csv, out_path, seed=42)

    assert list(labels) == list(fake_labels)
    assert np.allclose(embedding, fake_embedding)

    print("PASS: get_phate_embedding reuses a cached embedding newer than its distance matrix")


def test_get_phate_embedding_fits_phate_on_precomputed_distances():
    tmp_path = os.path.join(tempfile.mkdtemp(), 'embed_test_phate2')
    os.makedirs(tmp_path, exist_ok=True)
    out_path = os.path.join(tmp_path, 'phate.npz')
    if os.path.exists(out_path):
        os.remove(out_path)

    # same synthetic two-cluster setup as the UMAP test above
    rng = np.random.default_rng(0)
    n = 40
    names = (
        [f'A1_1uM_vem_frame_01_cell_mask_sampled_{i}' for i in range(n // 2)] +
        [f'naive_frame_01_cell_mask_sampled_{i}' for i in range(n // 2, n)]
    )
    points = np.vstack([
        rng.normal(loc=[0, 0], scale=0.3, size=(n // 2, 2)),
        rng.normal(loc=[10, 10], scale=0.3, size=(n // 2, 2)),
    ])
    dist_matrix = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    dist_dict = {(names[i], names[j]): dist_matrix[i, j] for i in range(n) for j in range(n) if i != j}

    class FakeUtilities:
        @staticmethod
        def read_gw_dists(path, header=True):
            return names, dist_dict
        @staticmethod
        def dist_mat_of_dict(d, names_):
            return dist_matrix

    original_utilities = embed_module.cajal.utilities
    embed_module.cajal.utilities = FakeUtilities()
    try:
        labels, embedding = get_phate_embedding('/fake/dist.csv', out_path, seed=42)
    finally:
        embed_module.cajal.utilities = original_utilities

    assert len(labels) == n
    assert embedding.shape == (n, 2)
    assert os.path.exists(out_path)
    # the two well-separated input clusters should still be separated in the PHATE output
    from scipy.spatial.distance import pdist, squareform
    phate_dist = squareform(pdist(embedding))
    within_a  = phate_dist[:n//2, :n//2][np.triu_indices(n//2, k=1)].mean()
    between   = phate_dist[:n//2, n//2:].mean()
    assert between > within_a, "expected the two input clusters to remain separated in the PHATE embedding"

    print("PASS: get_phate_embedding fits PHATE on a precomputed distance matrix and preserves cluster separation")


if __name__ == '__main__':
    test_reformat_name_handles_underscores_in_condition_name()
    test_get_umap_embedding_skips_if_output_is_newer_than_dist_csv()
    test_get_umap_embedding_refits_if_dist_csv_is_newer_than_output()
    test_get_umap_embedding_fits_umap_on_precomputed_distances()
    test_get_phate_embedding_skips_if_output_is_newer_than_dist_csv()
    test_get_phate_embedding_refits_if_dist_csv_is_newer_than_output()
    test_get_phate_embedding_fits_phate_on_precomputed_distances()
    print("\nAll tests passed.")
