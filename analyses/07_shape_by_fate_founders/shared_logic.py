import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

_THIS_DIR  = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, '..', '..'))
sys.path.insert(0, _REPO_ROOT)
from shared.classify import classify_subclass
from shared.lineage_tree import build_segments

##############################################################################
# Founder-level values
##############################################################################
#  The unit of replication here is a lineage's own FOUNDER segment, not
#  every row (pseudoreplication: the same physical cell tracked across
#  many frames) and not every segment in a lineage's own division tree
#  (segments sharing a lin_id are morphologically correlated - see
#  analyses/04_vem_144hr_lineage_relatedness's own mother-daughter/sister
#  relatedness result). This is the exact logic the 7 deleted one-off
#  *_by_fate_barplot_founders_only.py scripts each re-implemented once
#  per (modality, feature) - factored out ONE time here so main.py's own
#  driver loop never duplicates it again.


def founder_level_values_from_data(full_metadata: pd.DataFrame, shape_features: pd.DataFrame,
                                     modality: str, feature: str,
                                     dying_m_label: int, persisting_m_label: int, prolif_m_label: int,
                                     slow_k_labels: list[int], fast_k_labels: list[int]) -> pd.DataFrame:
    '''
    One row per founder lineage (lin_id): that founder's own mean
    `feature` value (averaged across whichever of its own frames have a
    valid, extracted mask) and its single eventual fate subclass. A
    lineage that never resolves a usable value or a usable subclass for
    its founder contributes no row at all, rather than a NaN/None one.

    This is the DataFrame-level core of founder_level_values() below -
    split out so a test can exercise it directly on small, constructed
    DataFrames, without round-tripping through CSV files on disk.

    Inputs:
        full_metadata:   one condition/run's own full {drug}_metadata.csv
                         - must have [lin_id, frame, node_id,
                         pred_node_id, pixel_id, has_mask, m_label,
                         k_label] (shared.lineage_tree.build_segments'
                         own required columns, plus has_mask/m_label/
                         k_label for subclass resolution)
        shape_features:  one run's own {condition}_shape_features.csv -
                         must have [modality, frame, pixel_id, area,
                         eccentricity, solidity] (shared.shape_features'
                         own output columns)
        modality:        'nuc' or 'cell' - which of shape_features' two
                         parallel per-pixel_id rows to read `feature` from
        feature:         'area', 'eccentricity', or 'solidity'
        dying_m_label, persisting_m_label, prolif_m_label,
        slow_k_labels, fast_k_labels: shared.classify.classify_subclass's
                         own classification-scheme arguments
    Outputs:
        founders: columns [subclass, value] - one row per founder
                  lineage with both a resolved value and a resolved,
                  unambiguous subclass
    '''
    modality_features = shape_features[shape_features['modality'] == modality]
    value_by_frame_pixel = modality_features.set_index(['frame', 'pixel_id'])[feature]
    assert value_by_frame_pixel.index.is_unique, (
        f"modality={modality!r}: shape_features has more than one row for some (frame, pixel_id) - "
        f"expected exactly one {modality}-modality row per tracked cell per frame"
    )

    full_metadata = full_metadata.assign(subclass=classify_subclass(
        full_metadata, dying_m_label=dying_m_label, persisting_m_label=persisting_m_label,
        prolif_m_label=prolif_m_label, slow_k_labels=slow_k_labels, fast_k_labels=fast_k_labels,
    ))
    # pixel_id isn't guaranteed unique within a frame for a row whose own
    # mask was ambiguous (build_masks.py's 'pixel_dup' failure reason) -
    # restricting to has_mask=True here is what keeps this lookup
    # unique. Note this does NOT mean such a row's own (frame, pixel_id)
    # is absent from shape_features: regionprops_table extracts one row
    # per REGION in the image, with no notion of which track that
    # region "belongs" to, so a pixel_dup collision's own key very much
    # DOES have a real, extracted value sitting at it - just one that
    # belongs to whichever OTHER lineage's row legitimately owns that
    # region. See valid_own_row below (keyed by lin_id too, not just
    # (frame, pixel_id)) for how a has_mask=False row's own founder is
    # kept from silently inheriting that other lineage's value/subclass.
    # This restriction must happen BEFORE building subclass_by_frame_pixel,
    # not after - a pixel_dup collision is exactly what would otherwise
    # make that lookup non-unique.
    subclass_lookup = full_metadata[full_metadata['has_mask']]
    subclass_by_frame_pixel = subclass_lookup.set_index(['frame', 'pixel_id'])['subclass']
    assert subclass_by_frame_pixel.index.is_unique, (
        f"modality={modality!r}, feature={feature!r}: subclass lookup still has duplicate "
        f"(frame, pixel_id) rows after restricting to has_mask=True - investigate before trusting "
        f"this lookup"
    )

    # one founder segment per lin_id: the ONE segment with parent=None
    # and the earliest starting frame. A lin_id can have more than one
    # parent=None segment if a tracking gap orphans a later fragment
    # (see shared.lineage_tree.build_segments' own docstring) - picking
    # the earliest-starting one correctly isolates the true founder
    # rather than a later, disconnected fragment.
    segments = build_segments(full_metadata)
    segments_by_lin_id: dict = {}
    for segment in segments:
        segments_by_lin_id.setdefault(segment.lin_id, []).append(segment)

    # value_by_frame_pixel/subclass_by_frame_pixel are keyed purely by
    # (frame, pixel_id), not by lin_id, because shape_features extracts
    # one row per REGION (regionprops_table doesn't know about tracks at
    # all), so a pixel_dup ambiguity - two DIFFERENT lin_id's rows both
    # claiming the same (frame, pixel_id), exactly one of which (if
    # either) actually owns that region - still leaves a real,
    # extracted value sitting at that key. build_segments never filters
    # on has_mask, so the has_mask=False "loser" row of such a
    # collision still forms its own, phantom founder segment - which
    # would otherwise silently inherit the OTHER lineage's own real
    # value and subclass via that shared key, fabricating a duplicate
    # data point (or worse, misattributing the wrong subclass, if the
    # two rows' own m_label/k_label differ) out of one real
    # measurement. Checking each observation against its OWN row's
    # has_mask status - keyed by (lin_id, frame, pixel_id), not just
    # (frame, pixel_id) - excludes exactly that phantom founder's own
    # observations while leaving the real founder's identical-looking
    # (frame, pixel_id) key untouched.
    valid_own_row = set(
        full_metadata.loc[full_metadata['has_mask'], ['lin_id', 'frame', 'pixel_id']]
        .itertuples(index=False, name=None)
    )

    rows = []
    for lin_id, lin_segments in segments_by_lin_id.items():
        root_segments = [s for s in lin_segments if s.parent is None]
        if not root_segments:
            continue   # shouldn't happen (every tree has at least one root), but skip rather than crash
        founder = min(root_segments, key=lambda s: min(frame for frame, _ in s.observations))

        own_observations = [
            (frame, pixel_id) for frame, pixel_id in founder.observations
            if (lin_id, frame, pixel_id) in valid_own_row
        ]

        values = [value_by_frame_pixel.get((frame, pixel_id)) for frame, pixel_id in own_observations]
        values = [v for v in values if v is not None]
        if not values:
            continue   # this founder's own mask never extracted at any of its own frames

        subclasses = {subclass_by_frame_pixel.get((frame, pixel_id)) for frame, pixel_id in own_observations}
        subclasses.discard(None)
        assert len(subclasses) <= 1, (
            f"lin_id {lin_id}: this founder segment's own observations carry more than one "
            f"distinct subclass ({subclasses}) - a segment is one physical cell's uninterrupted "
            f"lifetime, so its fate label should never change mid-segment"
        )
        if not subclasses:
            continue   # never resolved

        rows.append({'subclass': next(iter(subclasses)), 'value': sum(values) / len(values)})

    return pd.DataFrame(rows, columns=['subclass', 'value'])


def founder_level_values(shape_features_csv_path: str, metadata_csv_path: str, modality: str, feature: str,
                          dying_m_label: int, persisting_m_label: int, prolif_m_label: int,
                          slow_k_labels: list[int], fast_k_labels: list[int]) -> pd.DataFrame:
    '''
    CSV-reading wrapper around founder_level_values_from_data - the one
    function main.py's driver loop calls once per (run, modality,
    feature) combination. See founder_level_values_from_data for the
    actual logic and every argument's meaning.
    '''
    shape_features = pd.read_csv(shape_features_csv_path)
    full_metadata = pd.read_csv(metadata_csv_path)
    return founder_level_values_from_data(
        full_metadata, shape_features, modality, feature,
        dying_m_label=dying_m_label, persisting_m_label=persisting_m_label, prolif_m_label=prolif_m_label,
        slow_k_labels=slow_k_labels, fast_k_labels=fast_k_labels,
    )


##############################################################################
# Statistical tests
##############################################################################
#  Welch's t-test (unequal variances) is the PRIMARY test: founder-level
#  values are roughly continuous per-lineage means, and this repo's own
#  sample sizes are wildly unbalanced between conditions/fate classes
#  (e.g. 'persisting' was n=46 under naive vs. n=2888 under vem_1uM in
#  an earlier run of this same comparison) - Welch's test doesn't assume
#  equal variance OR equal n the way a pooled-variance Student's t-test
#  would, so it's the safer default here regardless of how each group's
#  own variance happens to compare.
#
#  Mann-Whitney U is reported ALONGSIDE it (not in place of it) as a
#  robustness check, not a replacement: a founder-level mean is an
#  average over a segment's own frames, so it's less extreme-skewed than
#  a single-cell measurement would be, but these are still per-lineage
#  morphology averages, not a quantity with any guarantee of
#  near-normality - a small group (e.g. n=46) is exactly where a few
#  outlying lineages could otherwise drive a t-test's result on its own.
#  Mann-Whitney is reported as a secondary diagnostic column (raw
#  p-value only, no stars, no FDR correction of its own - see main.py)
#  specifically so a reader can sanity-check that the two tests agree in
#  direction/significance, not to produce a second, independently
#  corrected set of stars.


def welch_ttest(values_a: np.ndarray, values_b: np.ndarray) -> tuple[float, float]:
    '''Welch's two-sample t-test (unequal variances). Returns (t_stat, p_value).'''
    result = stats.ttest_ind(values_a, values_b, equal_var=False)
    return float(result.statistic), float(result.pvalue)


def mannwhitney_u(values_a: np.ndarray, values_b: np.ndarray) -> tuple[float, float]:
    '''Two-sided Mann-Whitney U test. Returns (u_stat, p_value).'''
    result = stats.mannwhitneyu(values_a, values_b, alternative='two-sided')
    return float(result.statistic), float(result.pvalue)


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    '''
    Benjamini-Hochberg FDR-adjusted q-values, same order as the input
    p_values list. Standard step-up procedure: sort ascending, scale
    each by n/rank, then enforce monotonicity by a running minimum from
    the largest p-value down, finally clipping to [0, 1].

    Inputs:
        p_values: raw p-values, one per test in a single correction
                  family (e.g. this analysis's 48 Welch t-tests)
    Outputs:
        q_values: BH-adjusted q-value per input p-value, same order/length
    '''
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    assert n > 0, "benjamini_hochberg: p_values must be non-empty"

    order = np.argsort(p)
    ranks = np.arange(1, n + 1)
    scaled = p[order] * n / ranks
    # step-up: each q-value is the minimum of its own scaled p-value and
    # every larger-p-value entry's own scaled value - equivalent to a
    # running minimum computed from the LARGEST p-value down to the
    # smallest
    q_sorted = np.minimum.accumulate(scaled[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0, 1)

    q = np.empty(n)
    q[order] = q_sorted
    return q.tolist()


def significance_stars(p: float) -> str:
    '''Standard thresholds: *** p<0.001, ** p<0.01, * p<0.05, '' otherwise.'''
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return ''


##############################################################################
# Clean, aligned table printing
##############################################################################

def format_p(p: float) -> str:
    '''
    Fixed 4-decimal notation for any p-value that round-trips through
    it without printing as all zeros; scientific notation only once a
    p-value is small enough that fixed notation would otherwise show
    "0.0000" and hide how small it really is.
    '''
    if p < 0.0001:
        return f'{p:.2e}'
    return f'{p:.4f}'


def format_table(df: pd.DataFrame, formats: dict) -> str:
    '''
    Render `df` as a plain-text table with every column's own values
    formatted individually (via `formats`) and then right-aligned to
    that column's own widest formatted value plus its header - the
    "aligned decimal points, consistent precision" look the printed
    summaries use throughout this analysis, rather than relying on
    pandas' own default (which right-aligns raw floats but not
    uniformly-precision-formatted strings).

    Inputs:
        df:      any DataFrame
        formats: {column_name: formatter} - formatter is either a
                 printf-style format string (e.g. '{:.4f}') or a
                 one-argument callable returning a str (e.g. format_p).
                 A column not in `formats` is rendered with plain str().
    Outputs:
        one multi-line string: a header row, a '-'-rule row, then one
        row per `df` row, every column right-aligned to its own widest
        entry
    '''
    def render_cell(column, value):
        fmt = formats.get(column)
        if fmt is None:
            return str(value)
        if callable(fmt):
            return fmt(value)
        return fmt.format(value)

    rendered = {col: [render_cell(col, v) for v in df[col]] for col in df.columns}
    widths = {col: max(len(col), max((len(v) for v in rendered[col]), default=0)) for col in df.columns}

    header = '  '.join(col.rjust(widths[col]) for col in df.columns)
    rule = '-' * len(header)
    lines = [header, rule]
    for i in range(len(df)):
        lines.append('  '.join(rendered[col][i].rjust(widths[col]) for col in df.columns))
    return '\n'.join(lines)
