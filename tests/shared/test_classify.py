'''
Run directly: python3 tests/shared/test_classify.py
'''
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from shared.classify import classify_subclass, resolve_prolif_k_labels, load_central_prolif_scheme

# the scheme itself now lives in each analysis's own config.py (not a
# shared default) - these tests exercise classify_subclass() against the
# same scheme every analysis currently uses
DYING_M_LABEL, PERSISTING_M_LABEL, PROLIF_M_LABEL = 1, 2, 3
SLOW_K_LABELS, FAST_K_LABELS = [1, 2], [3, 4, 5, 6]


def test_all_eighteen_combined_labels_map_somewhere():
    rows = []
    for m in [1, 2, 3]:
        for k in [1, 2, 3, 4, 5, 6]:
            rows.append({'m_label': m, 'k_label': k})
    df = pd.DataFrame(rows)

    result = classify_subclass(df, DYING_M_LABEL, PERSISTING_M_LABEL, PROLIF_M_LABEL, SLOW_K_LABELS, FAST_K_LABELS)
    assert not result.isna().any()

    expected = {
        (1, 1): 'dying', (1, 2): 'dying', (1, 3): 'dying', (1, 4): 'dying', (1, 5): 'dying', (1, 6): 'dying',
        (2, 1): 'persisting', (2, 2): 'persisting', (2, 3): 'persisting', (2, 4): 'persisting', (2, 5): 'persisting', (2, 6): 'persisting',
        (3, 1): 'slow_prolif', (3, 2): 'slow_prolif',
        (3, 3): 'fast_prolif', (3, 4): 'fast_prolif', (3, 5): 'fast_prolif', (3, 6): 'fast_prolif',
    }
    for (m, k), expected_label in expected.items():
        actual = result[(df['m_label'] == m) & (df['k_label'] == k)].iloc[0]
        assert actual == expected_label, f"m_label={m}, k_label={k}: expected {expected_label}, got {actual}"

    print("PASS: all 18 (m_label, k_label) combinations map to the correct subclass")


def test_unmapped_combination_raises():
    df = pd.DataFrame({'m_label': [4], 'k_label': [1]})  # m_label=4 doesn't exist
    try:
        classify_subclass(df, DYING_M_LABEL, PERSISTING_M_LABEL, PROLIF_M_LABEL, SLOW_K_LABELS, FAST_K_LABELS)
    except ValueError as e:
        assert 'm_label' in str(e)
        print("PASS: an (m_label, k_label) combo outside the known scheme raises clearly, not silently")
        return
    raise AssertionError("expected classify_subclass to raise on an unmapped combination")


def test_resolve_prolif_k_labels_valid_lookup():
    scheme_by_condition = {
        'naive':   {'slow': [1, 2], 'fast': [3, 4, 5, 6]},
        'vem_1uM': {'slow': [1, 3], 'fast': [2, 4, 5, 6]},
    }
    slow, fast = resolve_prolif_k_labels(scheme_by_condition, 'vem_1uM')
    assert slow == [1, 3] and fast == [2, 4, 5, 6]
    print("PASS: resolve_prolif_k_labels returns the right (slow, fast) tuple for a configured condition")


def test_resolve_prolif_k_labels_missing_condition_raises():
    scheme_by_condition = {'naive': {'slow': [1, 2], 'fast': [3, 4, 5, 6]}}
    try:
        resolve_prolif_k_labels(scheme_by_condition, 'vem_1uM')
    except ValueError as e:
        assert 'vem_1uM' in str(e)
        assert 'naive' in str(e)
        print("PASS: a missing condition raises ValueError naming the missing condition and those that ARE configured")
        return
    raise AssertionError("expected resolve_prolif_k_labels to raise on a missing condition")


def test_resolve_prolif_k_labels_missing_key_raises():
    scheme_by_condition = {'naive': {'slow': [1, 2]}}   # no 'fast' key
    try:
        resolve_prolif_k_labels(scheme_by_condition, 'naive')
    except AssertionError as e:
        assert 'naive' in str(e) and 'fast' in str(e)
        print("PASS: a scheme missing 'slow'/'fast' key raises clearly, naming the condition")
        return
    raise AssertionError("expected resolve_prolif_k_labels to raise on a scheme missing a key")


def test_resolve_prolif_k_labels_overlapping_values_raises():
    scheme_by_condition = {'naive': {'slow': [1, 2], 'fast': [2, 3, 4, 5, 6]}}   # 2 is in both
    try:
        resolve_prolif_k_labels(scheme_by_condition, 'naive')
    except AssertionError as e:
        assert 'naive' in str(e)
        print("PASS: overlapping slow/fast k_label values raise clearly, naming the condition")
        return
    raise AssertionError("expected resolve_prolif_k_labels to raise on overlapping slow/fast values")


def test_load_central_prolif_scheme_loads_the_real_central_dict():
    scheme = load_central_prolif_scheme()

    # must match process_imaging_data/config.py's own registered
    # condition names (DRUG_DIRS/DAY0_FRAMES) exactly - this is the
    # whole point of it being the one central source of truth
    expected_conditions = {
        'naive', 'vem_1uM', 'vem_1uM_48hrsbefore', 'vem_1uM_144hrsbefore', 'gem_2.5nM', 'tram_6nM',
    }
    assert expected_conditions <= set(scheme), (
        f"load_central_prolif_scheme() is missing condition(s) {expected_conditions - set(scheme)} "
        f"that process_imaging_data/config.py registers elsewhere (DRUG_DIRS/DAY0_FRAMES)"
    )
    for condition, condition_scheme in scheme.items():
        assert set(condition_scheme) == {'slow', 'fast'}, (
            f"condition {condition!r}'s scheme has keys {sorted(condition_scheme)}, expected 'slow'/'fast'"
        )
    print("PASS: load_central_prolif_scheme() loads process_imaging_data/config.py's real "
          "PROLIF_K_LABELS_BY_CONDITION, keyed by its canonical condition names")


def test_load_central_prolif_scheme_does_not_collide_with_an_analysis_own_config_module():
    '''
    Simulates exactly the collision load_central_prolif_scheme()'s own
    docstring warns about: an analysis directory's bare `import config`
    already sitting in sys.modules['config'] (as every analysis's own
    config.py/select_cells.py/notebook does) when load_central_prolif_scheme()
    is called. A naive `import config` from inside load_central_prolif_scheme()
    would silently return THIS fake module instead of process_imaging_data's
    real one - prove that doesn't happen.
    '''
    import types
    fake_config = types.ModuleType('config')
    fake_config.PROLIF_K_LABELS_BY_CONDITION = {'not_a_real_condition': {'slow': [99], 'fast': [100]}}

    assert 'config' not in sys.modules, "test setup assumption violated: 'config' already in sys.modules"
    sys.modules['config'] = fake_config
    try:
        scheme = load_central_prolif_scheme()
    finally:
        del sys.modules['config']

    assert scheme is not fake_config.PROLIF_K_LABELS_BY_CONDITION
    assert 'not_a_real_condition' not in scheme
    assert 'vem_1uM' in scheme, "expected the real process_imaging_data/config.py's scheme, not the fake 'config' module's"
    print("PASS: load_central_prolif_scheme() returns the real process_imaging_data/config.py dict, "
          "not whatever a colliding sys.modules['config'] (an analysis's own config module) holds")


def test_repeat_condition_requires_explicit_prolif_scheme_entry():
    '''
    process_imaging_data/config.py's own REPEAT_CONDITIONS loop asserts
    that every '{condition}_repeat' it derives DRUG_DIRS/DAY0_FRAMES
    entries for also has its OWN explicit entry in
    PROLIF_K_LABELS_BY_CONDITION (never silently copied from the
    original - a repeat run's k-means clustering is refit independently,
    so its slow/fast scheme can genuinely differ). REPEAT_CONDITIONS is
    empty in the real file today, so this exercises that same validation
    logic directly (copied from process_imaging_data/config.py) against
    a synthetic REPEAT_CONDITIONS entry, to prove it actually fires
    rather than silently falling back to the original's scheme.
    '''
    drug_dirs = {'vem_1uM_144hrsbefore': '/fake/path'}
    prolif_k_labels_by_condition = {'vem_1uM_144hrsbefore': {'slow': [1, 2], 'fast': [3, 4, 5, 6]}}
    repeat_conditions = ['vem_1uM_144hrsbefore']   # no matching '..._repeat' entry added above

    def run_repeat_validation():
        for drug in repeat_conditions:
            assert drug in drug_dirs
            assert f'{drug}_repeat' in prolif_k_labels_by_condition, (
                f"REPEAT_CONDITIONS entry {drug!r} has no explicit {drug + '_repeat'!r} entry in "
                f"PROLIF_K_LABELS_BY_CONDITION - a repeat run's k-means clustering is refit independently, "
                f"so its slow/fast scheme can differ from the original's and must be confirmed and added "
                f"explicitly, not copied"
            )

    try:
        run_repeat_validation()
    except AssertionError as e:
        assert 'vem_1uM_144hrsbefore_repeat' in str(e)
        print("PASS: a REPEAT_CONDITIONS entry with no explicit '{condition}_repeat' PROLIF_K_LABELS_BY_CONDITION "
              "entry fails loudly, naming the missing repeat entry, instead of silently falling back to the "
              "original's scheme")
        return
    raise AssertionError("expected the repeat-condition validation to raise when no explicit repeat scheme entry exists")


if __name__ == '__main__':
    test_all_eighteen_combined_labels_map_somewhere()
    test_unmapped_combination_raises()
    test_resolve_prolif_k_labels_valid_lookup()
    test_resolve_prolif_k_labels_missing_condition_raises()
    test_resolve_prolif_k_labels_missing_key_raises()
    test_resolve_prolif_k_labels_overlapping_values_raises()
    test_load_central_prolif_scheme_loads_the_real_central_dict()
    test_load_central_prolif_scheme_does_not_collide_with_an_analysis_own_config_module()
    test_repeat_condition_requires_explicit_prolif_scheme_entry()
    print("\nAll tests passed.")
