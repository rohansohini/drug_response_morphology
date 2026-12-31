import pandas as pd

import config
from shared.classify import classify_subclass, resolve_prolif_k_labels


def select_founders(metadata: pd.DataFrame) -> pd.DataFrame:
    '''
    Select every founder (vem_1uM, frame 1, has_mask=True) cell for
    CAJAL - no sampling budget, unlike analyses/01_naive_vs_vem's
    select_cells.py: the whole point of this analysis is maximum power
    with no artificial sparsity, and a single frame has far fewer cells
    than a multi-frame combined run anyway (same precedent as
    analyses/03_vem_pretreatment's own single-frame, full-population
    selection).

    Unlike analyses/03_vem_pretreatment's frame-1 cells (whose day0_frame
    is NOT 1, so process_imaging_data hasn't classified them yet - see
    shared/lineage_fate.py's fate-MIXTURE resolution instead), vem_1uM's
    own day0_frame IS 1 (process_imaging_data/config.py's DAY0_FRAMES),
    so every frame-1 row here already has a real m_label/k_label and
    classify_subclass() resolves a single hard subclass per founder.

    Inputs:
        metadata: vem_1uM's full {drug}_metadata.csv (must have: frame,
                  has_mask, m_label, k_label, pixel_id)
    Outputs:
        selected: one row per founder, with 'condition', 'subclass', and
                  'sampled' (always True - extract_masks expects this
                  column name) columns added
    '''
    founders = metadata[metadata['has_mask'] & metadata['frame'].isin(config.FRAMES)].copy()
    assert len(founders) > 0, (
        f"no has_mask=True rows at frame(s) {config.FRAMES} in the given metadata - "
        f"check config.metadata_csv_path() points at the real vem_1uM metadata"
    )

    slow_k_labels, fast_k_labels = resolve_prolif_k_labels(config.PROLIF_K_LABELS_BY_CONDITION, config.CONDITION)

    founders['condition'] = config.CONDITION
    founders['subclass']  = classify_subclass(
        founders,
        dying_m_label=config.DYING_M_LABEL, persisting_m_label=config.PERSISTING_M_LABEL,
        prolif_m_label=config.PROLIF_M_LABEL,
        slow_k_labels=slow_k_labels, fast_k_labels=fast_k_labels,
    )
    founders['sampled'] = True

    return founders.reset_index(drop=True)
