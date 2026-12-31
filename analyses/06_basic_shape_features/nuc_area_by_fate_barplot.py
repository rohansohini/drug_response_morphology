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
from shared.lineage_tree import build_segments

FATE_ORDER = ['dying', 'persisting', 'slow_prolif', 'fast_prolif']
CONDITIONS = ['naive', 'vem_1uM']

rows = []
for condition in CONDITIONS:
    drug = config.CONDITIONS[condition]['drug']

    shape_features = pd.read_csv(config.shape_features_csv_path(condition))
    nuc_features = shape_features[shape_features['modality'] == 'nuc']
    area_by_frame_pixel = nuc_features.set_index(['frame', 'pixel_id'])['area']
    assert area_by_frame_pixel.index.is_unique, (
        f"{condition}: nuc_features has more than one row for some (frame, pixel_id) - "
        f"expected exactly one nuc-modality row per tracked cell per frame"
    )

    full_metadata = pd.read_csv(config.metadata_csv_path(drug))
    slow_k_labels, fast_k_labels = resolve_prolif_k_labels(config.PROLIF_K_LABELS_BY_CONDITION, condition)
    full_metadata = full_metadata.assign(subclass=classify_subclass(
        full_metadata, dying_m_label=config.DYING_M_LABEL, persisting_m_label=config.PERSISTING_M_LABEL,
        prolif_m_label=config.PROLIF_M_LABEL, slow_k_labels=slow_k_labels, fast_k_labels=fast_k_labels,
    ))
    # pixel_id isn't guaranteed unique within a frame for a row whose own
    # mask was ambiguous (build_masks.py's 'pixel_dup' failure reason) -
    # such a row never has a usable, attributable mask/area anyway (it's
    # never in nuc_features either, which is extracted straight from the
    # mask), so restricting to has_mask=True here only drops rows that
    # couldn't contribute an area value regardless.
    subclass_lookup = full_metadata[full_metadata['has_mask']]
    subclass_by_frame_pixel = subclass_lookup.set_index(['frame', 'pixel_id'])['subclass']
    assert subclass_by_frame_pixel.index.is_unique, (
        f"{condition}: subclass lookup still has duplicate (frame, pixel_id) rows after "
        f"restricting to has_mask=True - investigate before trusting this lookup"
    )

    # the raw per-frame rows above are NOT independent observations: the
    # same physical nucleus is tracked across many consecutive frames, so
    # treating each (cell, frame) row as its own sample massively
    # understates the real uncertainty (and inflates `count` to
    # meaningless hundred-thousands). The correct unit of replication
    # here is a SEGMENT - one physical cell's own uninterrupted lifetime
    # between divisions (shared.lineage_tree.build_segments, the same
    # abstraction every other relatedness/CV analysis in this repo
    # already uses for exactly this reason) - one area value (this
    # segment's own mean across whichever of its frames have a valid nuc
    # mask) and one fate label per segment, not per frame.
    segments = build_segments(full_metadata)
    for segment in segments:
        areas = [area_by_frame_pixel.get((frame, pixel_id)) for frame, pixel_id in segment.observations]
        areas = [a for a in areas if a is not None]
        if not areas:
            continue   # this segment's nucleus mask never extracted at any of its own frames

        subclasses = {subclass_by_frame_pixel.get((frame, pixel_id)) for frame, pixel_id in segment.observations}
        subclasses.discard(None)
        assert len(subclasses) <= 1, (
            f"{condition} lin_id {segment.lin_id}: this single segment's own observations carry "
            f"more than one distinct subclass ({subclasses}) - a segment is one physical cell's "
            f"uninterrupted lifetime, so its fate label should never change mid-segment"
        )
        if not subclasses:
            continue   # never resolved (e.g. this segment is entirely before day0)

        rows.append({'condition': condition, 'subclass': next(iter(subclasses)), 'area': sum(areas) / len(areas)})

all_rows = pd.DataFrame(rows)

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
