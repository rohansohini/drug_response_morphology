import os
import sys

import pandas as pd
import matplotlib.pyplot as plt

#  same re-anchoring boilerplate every notebook/main.py in this analysis
#  already uses
THIS_DIR   = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.abspath(os.path.join(THIS_DIR, '..', '..'))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, THIS_DIR)
import config
config.OUTPUT_DIR = os.path.join(THIS_DIR, config.OUTPUT_DIR)

from shared.classify import classify_subclass, resolve_prolif_k_labels

FATE_ORDER = ['dying', 'persisting', 'slow_prolif', 'fast_prolif']
CONDITIONS = ['naive', 'vem_1uM']

rows = []
for condition in CONDITIONS:
    drug = config.CONDITIONS[condition]['drug']

    shape_features = pd.read_csv(config.shape_features_csv_path(condition))
    nuc_features = shape_features[shape_features['modality'] == 'nuc']

    full_metadata = pd.read_csv(config.metadata_csv_path(drug))
    slow_k_labels, fast_k_labels = resolve_prolif_k_labels(config.PROLIF_K_LABELS_BY_CONDITION, condition)
    full_metadata = full_metadata.assign(subclass=classify_subclass(
        full_metadata, dying_m_label=config.DYING_M_LABEL, persisting_m_label=config.PERSISTING_M_LABEL,
        prolif_m_label=config.PROLIF_M_LABEL, slow_k_labels=slow_k_labels, fast_k_labels=fast_k_labels,
    ))

    # one row per cell's own RESOLVED fate (every frame that cell was
    # ever seen at shares the same subclass, since it's a per-lineage,
    # not per-frame, label here - day0_frame=1 means every tracked cell
    # already has it) - merge nuc area in on (frame, pixel_id)
    merged = nuc_features.merge(
        full_metadata[['frame', 'pixel_id', 'subclass']], on=['frame', 'pixel_id'], how='inner',
    )
    merged = merged.dropna(subset=['subclass'])
    merged['condition'] = condition
    rows.append(merged[['condition', 'subclass', 'area']])

all_rows = pd.concat(rows, ignore_index=True)

summary = all_rows.groupby(['condition', 'subclass'])['area'].agg(['mean', 'sem', 'count']).reset_index()
print(summary.to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 5))
bar_width = 0.35
x = range(len(FATE_ORDER))

for i, condition in enumerate(CONDITIONS):
    cond_summary = summary[summary['condition'] == condition].set_index('subclass').reindex(FATE_ORDER)
    offset = (i - 0.5) * bar_width
    ax.bar(
        [xi + offset for xi in x], cond_summary['mean'], bar_width,
        yerr=cond_summary['sem'], capsize=4, label=condition,
    )

ax.set_xticks(list(x))
ax.set_xticklabels(FATE_ORDER)
ax.set_ylabel('mean nuclear area (px)')
ax.set_title('Nuclear area by eventual fate: naive vs. vem_1uM')
ax.legend()
fig.tight_layout()

out_path = os.path.join(config.OUTPUT_DIR, 'plots', 'nuc_area_by_fate_barplot.png')
os.makedirs(os.path.dirname(out_path), exist_ok=True)
fig.savefig(out_path, dpi=200, bbox_inches='tight')
print(f"Saved to {out_path}")
