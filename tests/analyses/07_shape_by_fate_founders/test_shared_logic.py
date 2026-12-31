'''
Run directly: python3 tests/analyses/07_shape_by_fate_founders/test_shared_logic.py
'''
import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT    = os.path.join(os.path.dirname(__file__), '..', '..', '..')
ANALYSIS_DIR = os.path.join(REPO_ROOT, 'analyses', '07_shape_by_fate_founders')
sys.path.insert(0, REPO_ROOT)      # for shared_logic.py's `from shared.lineage_tree import ...`
sys.path.insert(0, ANALYSIS_DIR)   # for `import shared_logic`
import shared_logic

#  m_label: 1=dying, 2=persisting, 3=proliferator; k_label 5/6/etc split
#  slow/fast within proliferator - same scheme as config.py's own
#  DYING_M_LABEL/PERSISTING_M_LABEL/PROLIF_M_LABEL, passed explicitly
#  here (never imported) so this test never silently drifts if
#  config.py's own constants change.
DYING, PERSISTING, PROLIF = 1, 2, 3
SLOW_K, FAST_K = [1, 2], [5, 6]


def classify_kwargs():
    return dict(dying_m_label=DYING, persisting_m_label=PERSISTING, prolif_m_label=PROLIF,
                slow_k_labels=SLOW_K, fast_k_labels=FAST_K)


##############################################################################
# founder_level_values_from_data: 4 synthetic lineages exercising every
# case the deleted one-off scripts' own hand-verified logic had to handle
##############################################################################

def make_metadata_rows():
    '''
    columns: [lin_id, frame, node_id, pred_node_id, pixel_id, has_mask, m_label, k_label]

    lin_id 1: no division - one founder segment, 3 frames, dying.
    lin_id 2: one division - root (2 frames, fast-proliferator) divides
              into two daughters at frame 3; only the ROOT is the
              founder, the daughters must be ignored entirely.
    lin_id 3: a tracking-gap-orphaned fragment - the TRUE founder
              (frames 1-2, persisting) has an earlier start frame than
              a later, disconnected pred_node_id=0 fragment (frame 3
              only, dying) that must NOT be picked as the founder.
    lin_id 4 (+ a same-(frame,pixel_id) lin_id 5 row): a pixel_dup-style
              ambiguous duplicate key - two metadata rows share
              (frame=1, pixel_id=41), but only lin_id 4's own row has
              has_mask=True (slow-proliferator); lin_id 5's row is the
              ambiguous duplicate (has_mask=False) and must be dropped
              from the subclass lookup before it's built, not collide
              with it.
    '''
    return [
        # lin_id 1: no division
        (1, 1, 11, 0,  11, True, DYING, 0),
        (1, 2, 12, 11, 11, True, DYING, 0),
        (1, 3, 13, 12, 11, True, DYING, 0),

        # lin_id 2: root divides into two daughters at frame 3
        (2, 1, 21, 0,  21, True, PROLIF, 5),   # root, frame 1
        (2, 2, 22, 21, 21, True, PROLIF, 5),   # root, frame 2
        (2, 3, 23, 22, 25, True, PROLIF, 5),   # daughter A
        (2, 3, 24, 22, 26, True, PROLIF, 5),   # daughter B

        # lin_id 3: true founder (frames 1-2) + a later orphaned fragment (frame 3)
        (3, 1, 31, 0,  31, True, PERSISTING, 0),   # true founder, frame 1
        (3, 2, 32, 31, 31, True, PERSISTING, 0),   # true founder, frame 2
        (3, 3, 33, 0,  32, True, DYING,       0),  # orphaned fragment (pred reset to 0), frame 3

        # lin_id 4 + lin_id 5: pixel_dup-style ambiguous duplicate at (frame=1, pixel_id=41)
        (4, 1, 41, 0, 41, True,  PROLIF, 1),    # the real, attributable cell (slow-proliferator)
        (5, 1, 51, 0, 41, False, DYING,  0),    # the ambiguous duplicate - has_mask=False
    ]


def make_metadata():
    columns = ['lin_id', 'frame', 'node_id', 'pred_node_id', 'pixel_id', 'has_mask', 'm_label', 'k_label']
    return pd.DataFrame(make_metadata_rows(), columns=columns)


def make_shape_features():
    '''
    columns: [modality, frame, pixel_id, area, eccentricity, solidity]

    Only the (frame, pixel_id) cells that actually have a valid,
    extracted mask get a row here - mirrors
    shared.shape_features.extract_condition_shape_features's own
    output (a row only exists for a label regionprops_table actually
    found). lin_id 2's daughters (pixel_id 25, 26) and lin_id 3's
    orphaned fragment (pixel_id 32) DO get rows here (their masks were
    extracted fine) specifically so a bug that accidentally included
    them in the founder's own average would be caught by a wrong
    numeric answer, not just a missing-row KeyError.
    '''
    nuc_rows = [
        # lin_id 1 founder (frames 1-3): mean = (0.5+0.7+0.9)/3 = 0.7
        ('nuc', 1, 11, 100.0, 0.5, 0.80),
        ('nuc', 2, 11, 100.0, 0.7, 0.80),
        ('nuc', 3, 11, 100.0, 0.9, 0.80),
        # lin_id 2 root/founder (frames 1-2): mean = (0.3+0.3)/2 = 0.3
        ('nuc', 1, 21, 50.0, 0.3, 0.90),
        ('nuc', 2, 21, 50.0, 0.3, 0.90),
        # lin_id 2 daughters - must NEVER be included in the founder's own average
        ('nuc', 3, 25, 10.0, 0.99, 0.10),
        ('nuc', 3, 26, 10.0, 0.99, 0.10),
        # lin_id 3 true founder (frames 1-2): mean = (0.4+0.6)/2 = 0.5
        ('nuc', 1, 31, 70.0, 0.4, 0.70),
        ('nuc', 2, 31, 70.0, 0.6, 0.70),
        # lin_id 3 orphaned later fragment - must NEVER be picked as the founder
        ('nuc', 3, 32, 70.0, 0.99, 0.70),
        # lin_id 4: single frame, value = 0.2 (pixel_id 41 - the one real mask)
        ('nuc', 1, 41, 20.0, 0.2, 0.60),
    ]
    # a parallel 'cell' modality with DELIBERATELY different values, so a
    # test that asks for modality='cell' and gets modality='nuc' values
    # back (or vice versa) is caught by a wrong number, not just missing data
    cell_rows = [(modality.replace('nuc', 'cell'), frame, pixel_id, area * 3, ecc + 0.05, sol - 0.05)
                 for modality, frame, pixel_id, area, ecc, sol in nuc_rows]
    columns = ['modality', 'frame', 'pixel_id', 'area', 'eccentricity', 'solidity']
    return pd.DataFrame(nuc_rows + cell_rows, columns=columns)


def test_founder_selection_and_averaging_nuc_eccentricity():
    metadata = make_metadata()
    shape_features = make_shape_features()

    founders = shared_logic.founder_level_values_from_data(
        metadata, shape_features, modality='nuc', feature='eccentricity', **classify_kwargs())
    by_subclass_and_value = {(row.subclass, round(row.value, 10)) for row in founders.itertuples()}

    # 4, not 5: lin_id 5's own row (has_mask=False) still forms its own
    # one-row segment (build_segments never filters on has_mask), at
    # the SAME (frame=1, pixel_id=41) key lin_id 4's real cell owns.
    # value_by_frame_pixel/subclass_by_frame_pixel are keyed purely by
    # (frame, pixel_id), not by lin_id, so WITHOUT the valid_own_row
    # check, lin_id 5's founder would silently inherit lin_id 4's own
    # real value/subclass too - fabricating a second, duplicate founder
    # out of one real measurement (an earlier version of this function
    # did exactly that; this test originally documented it as
    # "expected" before the bug was caught and fixed). lin_id 5's own
    # row has has_mask=False, so valid_own_row correctly excludes it -
    # it contributes zero usable observations and so no founder row at
    # all, leaving exactly lin_id 1-4's own 4 founders.
    assert len(founders) == 4, f"expected 4 founders (lin_id 1-4; lin_id 5 has zero valid observations), got {len(founders)}:\n{founders}"
    assert ('dying', round(0.7, 10)) in by_subclass_and_value, "lin_id 1: no-division founder's own mean eccentricity"
    assert ('fast_prolif', round(0.3, 10)) in by_subclass_and_value, (
        "lin_id 2: the ROOT's own mean eccentricity (0.3) must be used, never the daughters' (0.99)"
    )
    assert ('persisting', round(0.5, 10)) in by_subclass_and_value, (
        "lin_id 3: the TRUE founder's (frames 1-2) own mean eccentricity (0.5) must be used, never the "
        "later orphaned fragment's (0.99) or its subclass ('dying')"
    )
    assert ('slow_prolif', round(0.2, 10)) in by_subclass_and_value, (
        "lin_id 4: its real, has_mask=True row's own subclass/value must resolve correctly despite the "
        "pixel_dup-style ambiguous duplicate at the same (frame, pixel_id)"
    )
    print("PASS: founder_level_values_from_data picks exactly the right founder segment, value, and "
          "subclass for a non-dividing lineage, a dividing lineage, a tracking-gap-orphaned fragment, "
          "and a pixel_dup-style ambiguous duplicate key")


def test_pixel_dup_phantom_founder_does_not_borrow_another_lineages_value():
    # the same scenario as above, but isolated and made maximally
    # damning: lin_id 5's own m_label differs from lin_id 4's (DYING vs
    # PROLIF), so IF lin_id 5's phantom founder ever inherited lin_id
    # 4's value via their shared (frame, pixel_id) key, it would show up
    # as a 'dying' row carrying 'slow_prolif's own value (100.0, not
    # 0.2) - a silent misattribution, not just a harmless duplicate.
    metadata = make_metadata()
    shape_features = make_shape_features()

    founders = shared_logic.founder_level_values_from_data(
        metadata, shape_features, modality='nuc', feature='eccentricity', **classify_kwargs())

    dying_rows = founders[founders['subclass'] == 'dying']
    assert len(dying_rows) == 1, (
        f"lin_id 5 (has_mask=False, m_label=DYING) must contribute NO founder row at all - it has zero "
        f"valid observations once its own row's has_mask=False is respected - so exactly lin_id 1's own "
        f"'dying' founder should remain, got {len(dying_rows)}:\n{dying_rows}"
    )
    assert np.isclose(dying_rows['value'].iloc[0], 0.7), (
        "the one remaining 'dying' founder must be lin_id 1's own (mean eccentricity 0.7), not a value "
        "borrowed from lin_id 4's unrelated 'slow_prolif' cell (0.2) via the shared (frame, pixel_id) key"
    )
    print("PASS: a pixel_dup phantom founder (has_mask=False) contributes zero rows, rather than silently "
          "inheriting another lineage's own value/subclass through their shared (frame, pixel_id) key")


def test_modality_selection_reads_the_right_column_source():
    metadata = make_metadata()
    shape_features = make_shape_features()

    nuc_founders = shared_logic.founder_level_values_from_data(
        metadata, shape_features, modality='nuc', feature='eccentricity', **classify_kwargs())
    cell_founders = shared_logic.founder_level_values_from_data(
        metadata, shape_features, modality='cell', feature='eccentricity', **classify_kwargs())

    nuc_value = nuc_founders.loc[nuc_founders['subclass'] == 'dying', 'value'].iloc[0]
    cell_value = cell_founders.loc[cell_founders['subclass'] == 'dying', 'value'].iloc[0]
    assert np.isclose(nuc_value, 0.7) and np.isclose(cell_value, 0.75), (
        f"modality='nuc'/'cell' must read their own separate rows (0.7 vs 0.75), got {nuc_value}/{cell_value}"
    )
    print("PASS: modality='nuc' vs 'cell' read their own separate shape_features rows, not each other's")


def test_feature_selection_reads_the_right_column():
    metadata = make_metadata()
    shape_features = make_shape_features()

    area_founders = shared_logic.founder_level_values_from_data(
        metadata, shape_features, modality='nuc', feature='area', **classify_kwargs())
    area_value = area_founders.loc[area_founders['subclass'] == 'dying', 'value'].iloc[0]
    assert np.isclose(area_value, 100.0), f"expected lin_id 1's own mean area (100.0), got {area_value}"
    print("PASS: feature='area' reads the area column, not eccentricity/solidity")


def test_duplicate_has_mask_true_rows_at_the_same_cell_raise():
    # if the pixel_dup restriction to has_mask=True somehow still left
    # TWO has_mask=True rows at the same (frame, pixel_id), the subclass
    # lookup would be genuinely ambiguous - this must raise, not silently
    # pick one arbitrarily
    metadata = make_metadata()
    bad_row = metadata[metadata['lin_id'] == 5].copy()
    bad_row['lin_id'] = 6
    bad_row['has_mask'] = True   # now BOTH rows at (frame=1, pixel_id=41) claim has_mask=True
    metadata = pd.concat([metadata, bad_row], ignore_index=True)
    shape_features = make_shape_features()

    try:
        shared_logic.founder_level_values_from_data(
            metadata, shape_features, modality='nuc', feature='eccentricity', **classify_kwargs())
    except AssertionError as e:
        assert 'duplicate' in str(e)
        print("PASS: two has_mask=True rows at the same (frame, pixel_id) raise instead of resolving silently")
        return
    raise AssertionError("expected an AssertionError for a genuinely ambiguous has_mask=True duplicate")


def test_a_segment_spanning_two_subclasses_raises():
    # a segment is one physical cell's uninterrupted lifetime - its
    # fate label must never change mid-segment. Force it to anyway
    # (lin_id 1's own continuation segment, frame 3 row given a
    # different m_label) and confirm this is caught, not silently
    # resolved to one arbitrary subclass
    metadata = make_metadata()
    metadata.loc[(metadata['lin_id'] == 1) & (metadata['frame'] == 3), 'm_label'] = PERSISTING
    shape_features = make_shape_features()

    try:
        shared_logic.founder_level_values_from_data(
            metadata, shape_features, modality='nuc', feature='eccentricity', **classify_kwargs())
    except AssertionError as e:
        assert 'more than one distinct subclass' in str(e)
        print("PASS: a founder segment whose own observations carry more than one subclass raises")
        return
    raise AssertionError("expected an AssertionError for a segment spanning two subclasses")


##############################################################################
# Statistical test sanity checks
##############################################################################

def test_welch_ttest_huge_mean_difference_is_significant_in_the_right_direction():
    rng = np.random.default_rng(0)
    a = rng.normal(loc=0.0, scale=1.0, size=200)
    b = rng.normal(loc=10.0, scale=1.0, size=200)   # hugely, obviously different

    t_stat, p = shared_logic.welch_ttest(a, b)
    assert p < 1e-10, f"a huge true mean difference should give a tiny p-value, got {p}"
    assert t_stat < 0, "a (mean much smaller) vs b (mean much larger) should give a negative t-statistic"
    assert shared_logic.significance_stars(p) == '***'
    print("PASS: welch_ttest gives a tiny p-value and the correct-signed t-statistic for a huge true "
          "mean difference, and significance_stars marks it '***'")


def test_welch_ttest_same_distribution_is_usually_not_significant():
    rng = np.random.default_rng(1)
    a = rng.normal(loc=5.0, scale=2.0, size=100)
    b = rng.normal(loc=5.0, scale=2.0, size=100)   # same distribution, independent draw

    t_stat, p = shared_logic.welch_ttest(a, b)
    assert p > 0.05, (
        f"two draws from the EXACT same distribution should not usually be flagged significant "
        f"at alpha=0.05, got p={p} (this is a fixed seed - if this ever fails, the seed, not the "
        f"test logic, is the first thing to suspect)"
    )
    print(f"PASS: welch_ttest on two draws from the same distribution gives p={p:.4f} (not significant)")


def test_welch_handles_unequal_sample_sizes_and_variances():
    # mirrors this repo's own real imbalance (e.g. persisting: n=46 vs n=2888)
    rng = np.random.default_rng(2)
    small_n_low_var = rng.normal(loc=0.60, scale=0.02, size=46)
    large_n_high_var = rng.normal(loc=0.70, scale=0.15, size=2888)

    t_stat, p = shared_logic.welch_ttest(small_n_low_var, large_n_high_var)
    assert p < 0.05, "a real, substantial mean shift should still be detected despite the size/variance imbalance"
    print("PASS: welch_ttest handles a large sample-size and variance imbalance sensibly")


def test_mannwhitney_agrees_in_direction_with_welch():
    rng = np.random.default_rng(3)
    a = rng.exponential(scale=1.0, size=150)         # skewed
    b = rng.exponential(scale=1.0, size=150) + 3.0    # same skew, shifted well above a

    _, p_welch = shared_logic.welch_ttest(a, b)
    _, p_mwu = shared_logic.mannwhitney_u(a, b)
    assert p_welch < 0.05 and p_mwu < 0.05, (
        f"both tests should agree a shifted, skewed distribution is significantly different "
        f"(p_welch={p_welch}, p_mwu={p_mwu})"
    )
    print("PASS: mannwhitney_u agrees with welch_ttest's significance call on a shifted, skewed distribution")


def test_benjamini_hochberg_known_example():
    # textbook check: q-values must be >= their own raw p-values, monotonic
    # in sorted-p order, and the single smallest p-value's own q-value must
    # equal p * n / 1 (rank 1) before any step-up adjustment could lower it
    p_values = [0.001, 0.01, 0.02, 0.04, 0.5, 0.8]
    q_values = shared_logic.benjamini_hochberg(p_values)

    assert len(q_values) == len(p_values)
    for p, q in zip(p_values, q_values):
        assert q >= p - 1e-12, f"a BH q-value must never be smaller than its own raw p-value (p={p}, q={q})"
    order = np.argsort(p_values)
    q_sorted = [q_values[i] for i in order]
    assert all(q_sorted[i] <= q_sorted[i + 1] + 1e-12 for i in range(len(q_sorted) - 1)), (
        "q-values must be non-decreasing when sorted by their own raw p-value"
    )
    print(f"PASS: benjamini_hochberg gives q-values {[round(q, 4) for q in q_values]} for p-values {p_values} "
          f"- each >= its own raw p-value, monotonic in p-order")


def test_benjamini_hochberg_many_nulls_controls_false_discoveries():
    # 48 p-values, like this analysis's own family: 3 truly different
    # (tiny raw p) mixed with 45 null comparisons (uniform p in [0,1],
    # as a true null's p-value is by construction) - BH should flag
    # the 3 real ones and should not flag most of the 45 nulls
    rng = np.random.default_rng(4)
    real_p = [1e-6, 1e-7, 1e-8]
    null_p = rng.uniform(0, 1, size=45).tolist()
    p_values = real_p + null_p
    q_values = shared_logic.benjamini_hochberg(p_values)

    for q in q_values[:3]:
        assert q < 0.05, f"a genuinely tiny raw p-value should still clear q<0.05 after BH, got q={q}"
    n_null_flagged = sum(1 for q in q_values[3:] if q < 0.05)
    assert n_null_flagged <= 5, (
        f"BH should flag only a small minority of 45 true nulls at q<0.05 (got {n_null_flagged}/45) - "
        f"if this is flaky, the fixed seed above is the first thing to check"
    )
    print(f"PASS: benjamini_hochberg flags all 3 real effects (q<0.05) and only {n_null_flagged}/45 nulls")


def test_significance_stars_thresholds():
    assert shared_logic.significance_stars(0.2) == ''
    assert shared_logic.significance_stars(0.049) == '*'
    assert shared_logic.significance_stars(0.009) == '**'
    assert shared_logic.significance_stars(0.0009) == '***'
    # boundary values themselves are NOT significant at that level (strict <)
    assert shared_logic.significance_stars(0.05) == ''
    assert shared_logic.significance_stars(0.01) == '*'
    assert shared_logic.significance_stars(0.001) == '**'
    print("PASS: significance_stars applies strict-< thresholds at 0.05/0.01/0.001 correctly")


def test_format_p_switches_to_scientific_only_when_small():
    assert shared_logic.format_p(0.1234) == '0.1234'
    assert shared_logic.format_p(0.0005) == '0.0005'
    assert shared_logic.format_p(0.00001) == '1.00e-05'
    print("PASS: format_p stays fixed-decimal until a p-value is too small for 4 decimals to show it")


def test_format_table_aligns_columns_and_applies_formatters():
    df = pd.DataFrame({'name': ['a', 'bb'], 'value': [1.5, 22.25]})
    rendered = shared_logic.format_table(df, {'value': '{:.2f}'})
    lines = rendered.split('\n')
    assert lines[0] == 'name  value'
    assert lines[2] == '   a   1.50'
    assert lines[3] == '  bb  22.25'
    print("PASS: format_table right-aligns every column to its own widest entry and applies per-column formatters")


if __name__ == '__main__':
    test_founder_selection_and_averaging_nuc_eccentricity()
    test_pixel_dup_phantom_founder_does_not_borrow_another_lineages_value()
    test_modality_selection_reads_the_right_column_source()
    test_feature_selection_reads_the_right_column()
    test_duplicate_has_mask_true_rows_at_the_same_cell_raise()
    test_a_segment_spanning_two_subclasses_raises()

    test_welch_ttest_huge_mean_difference_is_significant_in_the_right_direction()
    test_welch_ttest_same_distribution_is_usually_not_significant()
    test_welch_handles_unequal_sample_sizes_and_variances()
    test_mannwhitney_agrees_in_direction_with_welch()
    test_benjamini_hochberg_known_example()
    test_benjamini_hochberg_many_nulls_controls_false_discoveries()
    test_significance_stars_thresholds()
    test_format_p_switches_to_scientific_only_when_small()
    test_format_table_aligns_columns_and_applies_formatters()

    print("\nAll tests passed.")
