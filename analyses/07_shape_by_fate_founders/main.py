import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#  same re-anchoring boilerplate every analysis's own main.py already uses
ANALYSIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT    = os.path.abspath(os.path.join(ANALYSIS_DIR, '..', '..'))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, ANALYSIS_DIR)

import config
from shared.classify import resolve_prolif_k_labels
from shared_logic import (
    founder_level_values, welch_ttest, mannwhitney_u, benjamini_hochberg, significance_stars,
    format_p, format_table,
)

#  naive=blue, vem_1uM=orange - the repeat of each gets the SAME color,
#  hatched, so a reproducibility check is visually obvious at a glance
#  (same color = same drug, hatch = repeat run of it, not a third
#  condition). Bar order within a fate class follows config.RUN_NAMES:
#  naive, naive_repeat, vem_1uM, vem_1uM_repeat - original/repeat pairs
#  always sit next to each other.
_RUN_STYLE = {
    'naive':          {'color': 'tab:blue',   'hatch': None},
    'naive_repeat':   {'color': 'tab:blue',   'hatch': '//'},
    'vem_1uM':        {'color': 'tab:orange', 'hatch': None},
    'vem_1uM_repeat': {'color': 'tab:orange', 'hatch': '//'},
}


def load_all_founder_values() -> dict:
    '''
    founder_level_values(), once per (run, modality, feature) -
    exactly the 4 x 2 x 3 = 24 combinations this analysis covers, each
    loaded exactly once (never re-derived per fate class or per
    comparison - every downstream table/plot slices this same cached
    per-run DataFrame by its own 'subclass' column instead).

    Outputs:
        founders: {(run_name, modality, feature): DataFrame[subclass, value]}
    '''
    founders = {}
    for run in config.RUNS:
        slow_k_labels, fast_k_labels = resolve_prolif_k_labels(config.PROLIF_K_LABELS_BY_CONDITION, run['drug'])
        shape_csv = config.shape_features_csv_path(run)
        metadata_csv = config.metadata_csv_path(run)
        print(f"Loading {run['name']!r} ({shape_csv}, {metadata_csv})...")
        for modality in config.MODALITIES:
            for feature in config.FEATURES:
                df = founder_level_values(
                    shape_csv, metadata_csv, modality, feature,
                    dying_m_label=config.DYING_M_LABEL, persisting_m_label=config.PERSISTING_M_LABEL,
                    prolif_m_label=config.PROLIF_M_LABEL, slow_k_labels=slow_k_labels, fast_k_labels=fast_k_labels,
                )
                founders[(run['name'], modality, feature)] = df
    return founders


def build_descriptive_table(founders: dict) -> pd.DataFrame:
    '''
    One row per (feature, modality, run, fate class): mean, sem, n of
    that group's own founder-level values. A combination with zero
    founders in that fate class still gets a row (mean/sem as NaN, n=0)
    rather than being silently dropped - missing data should be visible
    in the printed table, not just absent from it (see main()'s own
    '.' rendering for NaN, the same missing-value convention Stata uses).
    '''
    rows = []
    for feature in config.FEATURES:
        for modality in config.MODALITIES:
            for run_name in config.RUN_NAMES:
                df = founders[(run_name, modality, feature)]
                for subclass in config.FATE_ORDER:
                    values = df.loc[df['subclass'] == subclass, 'value']
                    n = len(values)
                    mean = values.mean() if n > 0 else np.nan
                    sem = values.sem() if n > 1 else np.nan
                    rows.append({
                        'feature': feature, 'modality': modality, 'run': run_name, 'subclass': subclass,
                        'mean': mean, 'sem': sem, 'n': n,
                    })
    return pd.DataFrame(rows)


def build_significance_table(founders: dict) -> pd.DataFrame:
    '''
    One row per (feature, modality, fate class, comparison) - 3 x 2 x 4
    x 2 = 48 rows, each one Welch t-test (primary) plus a Mann-Whitney U
    (secondary robustness check - see shared_logic.py's own comment on
    why it's reported but not separately FDR-corrected) between that
    fate class's own founder-level values under the comparison's two
    runs (e.g. 'naive' vs. 'vem_1uM').

    A (feature, modality, fate class, comparison) combination where
    either side has fewer than 2 founders can't support a variance
    estimate at all - it gets a row with n_a/n_b reported but every
    test statistic as NaN, EXCLUDED from the Benjamini-Hochberg family
    below (there's no p-value to correct), rather than silently
    skipped or crashing on scipy's own zero-variance warning.

    Benjamini-Hochberg FDR correction (shared_logic.benjamini_hochberg)
    is applied ONCE, across every one of this table's own computed
    Welch p-values together (not per-feature or per-modality) - this
    analysis runs 48 simultaneous comparisons in one pass specifically
    to ask the same two questions (does vemurafenib shift this fate
    class's shape? does that shift replicate?) 24 times over, across
    every (feature, modality) combination; treating each of those 48
    raw p-values as independently meaningful on its own would let
    chance alone produce several "significant" results out of 48 looks,
    even if nothing were really going on. BH controls the FALSE
    DISCOVERY RATE across the whole family (expected proportion of
    false positives among the significant q<0.05 hits), which is the
    standard, less conservative alternative to a flat Bonferroni
    correction (dividing alpha by 48) for a family this size - it's
    judged more useful here precisely because this analysis's own point
    is to see WHICH of several related comparisons replicate, not to
    protect a single pre-registered hypothesis at all costs.
    '''
    rows = []
    for feature in config.FEATURES:
        for modality in config.MODALITIES:
            for fate_class in config.FATE_ORDER:
                for run_a, run_b in config.COMPARISONS:
                    values_a = founders[(run_a, modality, feature)]
                    values_a = values_a.loc[values_a['subclass'] == fate_class, 'value'].to_numpy()
                    values_b = founders[(run_b, modality, feature)]
                    values_b = values_b.loc[values_b['subclass'] == fate_class, 'value'].to_numpy()

                    row = {
                        'feature': feature, 'modality': modality, 'subclass': fate_class,
                        'comparison': f'{run_a} vs {run_b}',
                        'n_a': len(values_a), 'n_b': len(values_b),
                        'mean_a': values_a.mean() if len(values_a) else np.nan,
                        'mean_b': values_b.mean() if len(values_b) else np.nan,
                        't_stat': np.nan, 'p_welch': np.nan, 'u_stat': np.nan, 'p_mwu': np.nan,
                    }
                    if len(values_a) >= 2 and len(values_b) >= 2:
                        row['t_stat'], row['p_welch'] = welch_ttest(values_a, values_b)
                        row['u_stat'], row['p_mwu'] = mannwhitney_u(values_a, values_b)
                    rows.append(row)

    table = pd.DataFrame(rows)
    table['mean_diff'] = table['mean_b'] - table['mean_a']

    has_p = table['p_welch'].notna()
    table['q_bh'] = np.nan
    table.loc[has_p, 'q_bh'] = benjamini_hochberg(table.loc[has_p, 'p_welch'].tolist())
    table['stars'] = table['q_bh'].apply(lambda q: significance_stars(q) if pd.notna(q) else '')
    return table


def print_descriptive_table(descriptive: pd.DataFrame) -> None:
    print("\n" + "=" * 78)
    print("DESCRIPTIVE SUMMARY - founder-level mean, SEM, n per (feature, modality, run, fate class)")
    print("=" * 78)
    for feature in config.FEATURES:
        for modality in config.MODALITIES:
            sub = descriptive[(descriptive['feature'] == feature) & (descriptive['modality'] == modality)]
            sub = sub[['run', 'subclass', 'mean', 'sem', 'n']].reset_index(drop=True)
            print(f"\n--- {feature} / {modality} ---")
            print(format_table(sub, {
                'mean': lambda v: '.' if pd.isna(v) else f'{v:.4f}',
                'sem':  lambda v: '.' if pd.isna(v) else f'{v:.4f}',
                'n':    '{:d}',
            }))


def print_significance_table(significance: pd.DataFrame) -> None:
    print("\n" + "=" * 78)
    print("SIGNIFICANCE TESTS - Welch t-test (primary, BH-FDR-corrected q/stars across all 48 tests),")
    print("Mann-Whitney U (secondary robustness check, raw p only - see shared_logic.py)")
    print("=" * 78)
    display = significance[[
        'feature', 'modality', 'subclass', 'comparison', 'n_a', 'n_b', 'mean_diff',
        't_stat', 'p_welch', 'q_bh', 'stars', 'p_mwu',
    ]].reset_index(drop=True)
    print(format_table(display, {
        'mean_diff': lambda v: '.' if pd.isna(v) else f'{v:+.4f}',
        't_stat':    lambda v: '.' if pd.isna(v) else f'{v:.3f}',
        'p_welch':   lambda v: '.' if pd.isna(v) else format_p(v),
        'q_bh':      lambda v: '.' if pd.isna(v) else format_p(v),
        'p_mwu':     lambda v: '.' if pd.isna(v) else format_p(v),
    }))
    print("\nStars reflect the BH-FDR-adjusted q-value (q<0.05 '*', q<0.01 '**', q<0.001 '***'), not the")
    print("raw p-value - see build_significance_table's own docstring for why 48 simultaneous tests get")
    print("a family-wise FDR correction rather than being read as 48 independent raw p-values.")


def plot_feature(feature: str, descriptive: pd.DataFrame) -> str:
    '''One figure per feature: 2 subplots (nuc | cell), 4 fate classes on the x-axis, 4 bars each.'''
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
    bar_width = 0.2
    offsets = {name: (i - 1.5) * bar_width for i, name in enumerate(config.RUN_NAMES)}
    x = np.arange(len(config.FATE_ORDER))

    for ax, modality in zip(axes, config.MODALITIES):
        sub = descriptive[(descriptive['feature'] == feature) & (descriptive['modality'] == modality)]
        for run_name in config.RUN_NAMES:
            run_sub = sub[sub['run'] == run_name].set_index('subclass').reindex(config.FATE_ORDER)
            style = _RUN_STYLE[run_name]
            ax.bar(
                x + offsets[run_name], run_sub['mean'], bar_width,
                yerr=run_sub['sem'], capsize=3, label=run_name,
                color=style['color'], hatch=style['hatch'], edgecolor='black', linewidth=0.6,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(config.FATE_ORDER, rotation=20)
        ax.set_title(modality)
        ax.set_ylabel(f'mean {feature}')

    axes[0].legend(loc='best', fontsize=8)
    fig.suptitle(f'{feature} by eventual fate (founders only): naive vs. vem_1uM, original vs. repeat')
    fig.tight_layout()

    out_path = os.path.join(config.PLOTS_DIR, f'{feature}_by_fate_founders.png')
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return out_path


def main():
    os.makedirs(config.PLOTS_DIR, exist_ok=True)

    founders = load_all_founder_values()

    descriptive = build_descriptive_table(founders)
    print_descriptive_table(descriptive)
    descriptive_csv = os.path.join(config.OUTPUT_DIR, 'descriptive_summary.csv')
    descriptive.to_csv(descriptive_csv, index=False)
    print(f"\nSaved {descriptive_csv}")

    significance = build_significance_table(founders)
    print_significance_table(significance)
    significance_csv = os.path.join(config.OUTPUT_DIR, 'significance_tests.csv')
    significance.to_csv(significance_csv, index=False)
    print(f"Saved {significance_csv}")

    print()
    for feature in config.FEATURES:
        out_path = plot_feature(feature, descriptive)
        print(f"Saved {out_path}")

    print("\nDone.")


if __name__ == '__main__':
    main()
