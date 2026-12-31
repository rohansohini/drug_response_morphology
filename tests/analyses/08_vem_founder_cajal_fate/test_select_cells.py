'''
Run directly: python3 tests/analyses/08_vem_founder_cajal_fate/test_select_cells.py
'''
import os
import sys

import pandas as pd

REPO_ROOT    = os.path.join(os.path.dirname(__file__), '..', '..', '..')
ANALYSIS_DIR = os.path.join(REPO_ROOT, 'analyses', '08_vem_founder_cajal_fate')
sys.path.insert(0, REPO_ROOT)      # for select_cells.py's `from shared.classify import ...`
sys.path.insert(0, ANALYSIS_DIR)   # for `import config` / `from select_cells import ...`
import config
from select_cells import select_founders

slow_k_labels, fast_k_labels = config.PROLIF_K_LABELS_BY_CONDITION[config.CONDITION]['slow'], \
                                config.PROLIF_K_LABELS_BY_CONDITION[config.CONDITION]['fast']


def make_metadata():
    rows = [
        # frame 1 (founders) - one of each subclass, all has_mask=True
        {'frame': 1, 'pixel_id': 1, 'm_label': config.DYING_M_LABEL,      'k_label': slow_k_labels[0], 'has_mask': True},
        {'frame': 1, 'pixel_id': 2, 'm_label': config.PERSISTING_M_LABEL, 'k_label': slow_k_labels[0], 'has_mask': True},
        {'frame': 1, 'pixel_id': 3, 'm_label': config.PROLIF_M_LABEL,     'k_label': slow_k_labels[0], 'has_mask': True},
        {'frame': 1, 'pixel_id': 4, 'm_label': config.PROLIF_M_LABEL,     'k_label': fast_k_labels[0], 'has_mask': True},
        # frame 1, has_mask=False - must be excluded
        {'frame': 1, 'pixel_id': 5, 'm_label': config.PROLIF_M_LABEL,     'k_label': fast_k_labels[0], 'has_mask': False},
        # frame 2 - not a founder, must be excluded entirely regardless of has_mask
        {'frame': 2, 'pixel_id': 6, 'm_label': config.PROLIF_M_LABEL,     'k_label': fast_k_labels[0], 'has_mask': True},
    ]
    return pd.DataFrame(rows)


def test_select_founders_keeps_only_frame_1_has_mask_rows():
    metadata = make_metadata()
    selected = select_founders(metadata)

    assert set(selected['frame'].unique()) == {1}
    assert len(selected) == 4   # pixel_id 5 (has_mask=False) and 6 (frame 2) excluded
    assert set(selected['pixel_id']) == {1, 2, 3, 4}

    print("PASS: select_founders keeps only has_mask=True rows at the configured founder frame(s)")


def test_select_founders_assigns_correct_subclass_and_sampled_condition():
    metadata = make_metadata()
    selected = select_founders(metadata)

    by_pixel = selected.set_index('pixel_id')['subclass'].to_dict()
    assert by_pixel[1] == 'dying'
    assert by_pixel[2] == 'persisting'
    assert by_pixel[3] == 'slow_prolif'
    assert by_pixel[4] == 'fast_prolif'

    assert (selected['sampled'] == True).all()
    assert (selected['condition'] == config.CONDITION).all()

    print("PASS: select_founders assigns the correct subclass per founder, and sets sampled=True/condition")


def test_select_founders_selects_every_founder_with_no_sampling_budget():
    # the whole point: no subsampling at all, unlike analyses/01_naive_vs_vem -
    # every has_mask=True founder must survive, however many there are
    n = 500
    rows = [
        {'frame': 1, 'pixel_id': i, 'm_label': config.PROLIF_M_LABEL, 'k_label': fast_k_labels[0], 'has_mask': True}
        for i in range(n)
    ]
    metadata = pd.DataFrame(rows)
    selected = select_founders(metadata)

    assert len(selected) == n, f"expected every one of {n} founders to be selected (no sampling budget), got {len(selected)}"
    print(f"PASS: select_founders selects all {n} founders with no subsampling")


def test_select_founders_raises_on_unresolvable_subclass():
    # an (m_label, k_label) combination that matches no subclass at all
    # (e.g. m_label never classified, or a k_label outside both the
    # slow/fast lists) must raise loudly, not silently drop or
    # mis-classify the row - this also doubles as a safety net for the
    # assumption documented in config.py: vem_1uM's frame 1 IS day 0, so
    # every founder should already have a REAL m_label/k_label.
    metadata = pd.DataFrame([
        {'frame': 1, 'pixel_id': 1, 'm_label': config.PROLIF_M_LABEL, 'k_label': 9999, 'has_mask': True},
    ])

    try:
        select_founders(metadata)
    except ValueError as e:
        assert 'subclass' in str(e).lower()
        print("PASS: select_founders propagates classify_subclass's error for an unresolvable (m_label, k_label)")
        return
    raise AssertionError("expected select_founders to raise for an (m_label, k_label) combo matching no subclass")


def test_select_founders_raises_when_nothing_to_select():
    metadata = pd.DataFrame([
        {'frame': 2, 'pixel_id': 1, 'm_label': config.PROLIF_M_LABEL, 'k_label': fast_k_labels[0], 'has_mask': True},
    ])

    try:
        select_founders(metadata)
    except AssertionError as e:
        assert 'no has_mask' in str(e).lower() or 'nothing' in str(e).lower() or 'frame' in str(e).lower()
        print("PASS: select_founders raises clearly when no founder rows are present")
        return
    raise AssertionError("expected select_founders to raise when there are no founder rows at all")


if __name__ == '__main__':
    test_select_founders_keeps_only_frame_1_has_mask_rows()
    test_select_founders_assigns_correct_subclass_and_sampled_condition()
    test_select_founders_selects_every_founder_with_no_sampling_budget()
    test_select_founders_raises_on_unresolvable_subclass()
    test_select_founders_raises_when_nothing_to_select()
    print("\nAll tests passed.")
