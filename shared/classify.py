import numpy as np
import pandas as pd


def classify_subclass(df: pd.DataFrame, dying_m_label: int, persisting_m_label: int, prolif_m_label: int,
                       slow_k_labels: list[int], fast_k_labels: list[int]) -> pd.Series:
    '''
    Assign each row's subclass: 'dying', 'persisting', 'slow_prolif', or
    'fast_prolif', from its m_label/k_label.

    The m_label/k_label -> subclass mapping comes from process_imaging_data's
    cloneClassification (see process_imaging_data/README.md), but the
    specific numeric scheme (which m_label means 'dying', which k_labels
    are 'slow' vs 'fast') is domain knowledge about the upstream k-means
    clustering that isn't derivable from this repo - each analysis
    declares it explicitly in its own config.py rather than this function
    assuming a fixed default, so the scheme is visible right next to
    everything else about how that analysis was run.

    Inputs:
        df:                 must have m_label, k_label columns
        dying_m_label:      m_label value meaning 'dying'
        persisting_m_label: m_label value meaning 'persisting'
        prolif_m_label:     m_label value meaning 'proliferator' (split
                            into slow_prolif/fast_prolif by k_label)
        slow_k_labels:      k_label values meaning 'slow' proliferator
        fast_k_labels:      k_label values meaning 'fast' proliferator
    Outputs:
        subclass: one label per row, same index as df
    '''
    conditions = [
        df['m_label'] == dying_m_label,
        df['m_label'] == persisting_m_label,
        (df['m_label'] == prolif_m_label) & df['k_label'].isin(slow_k_labels),
        (df['m_label'] == prolif_m_label) & df['k_label'].isin(fast_k_labels),
    ]
    choices = ['dying', 'persisting', 'slow_prolif', 'fast_prolif']

    subclass = pd.Series(np.select(conditions, choices, default=None), index=df.index)

    unmatched = subclass.isna()
    if unmatched.any():
        bad = df.loc[unmatched, ['m_label', 'k_label']].drop_duplicates()
        raise ValueError(
            f"{unmatched.sum()} row(s) have an (m_label, k_label) combination that doesn't map to "
            f"any subclass: {bad.to_dict('records')} - check this analysis's config.py classification constants"
        )

    return subclass


def resolve_prolif_k_labels(scheme_by_condition: dict, condition: str) -> tuple[list[int], list[int]]:
    '''
    Look up a condition's own slow/fast proliferator k_label scheme.

    k_label's slow/fast meaning comes from an upstream k-means clustering
    fit INDEPENDENTLY per raw experiment - which numeric k_label values
    mean 'slow' vs. 'fast' proliferator isn't guaranteed stable across
    conditions, or even across a repeat run of a condition vs. its
    original run (see each analysis's own config.py). Each analysis
    therefore keys its scheme by condition rather than declaring one flat
    pair of lists for everything it touches - this centralizes the
    lookup+validation that would otherwise be duplicated at every call
    site that needs a condition's own slow_k_labels/fast_k_labels before
    calling classify_subclass or compute_frame1_fate_percentages.

    Inputs:
        scheme_by_condition: {condition: {'slow': [k_label, ...], 'fast': [k_label, ...]}}
        condition:            which condition's scheme to look up
    Outputs:
        (slow_k_labels, fast_k_labels)
    '''
    if condition not in scheme_by_condition:
        raise ValueError(
            f"no slow/fast k_label scheme configured for condition {condition!r} - "
            f"configured condition(s): {sorted(scheme_by_condition)}"
        )
    scheme = scheme_by_condition[condition]

    missing_keys = {'slow', 'fast'} - set(scheme)
    assert not missing_keys, (
        f"condition {condition!r}'s scheme is missing key(s) {sorted(missing_keys)} - "
        f"expected a dict with both 'slow' and 'fast' keys"
    )

    slow_k_labels, fast_k_labels = scheme['slow'], scheme['fast']
    overlap = set(slow_k_labels) & set(fast_k_labels)
    assert not overlap, (
        f"condition {condition!r}'s 'slow' and 'fast' k_label lists share value(s) {sorted(overlap)} - "
        f"a k_label can't mean both slow and fast proliferator for the same condition"
    )

    return slow_k_labels, fast_k_labels
