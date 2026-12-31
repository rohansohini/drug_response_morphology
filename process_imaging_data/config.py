import os

# ============================================================
#  EDIT THESE FOUR PER YOUR OWN RAW DATA / EXPERIMENTS
# ============================================================

#  Path to each condition's raw data folder. Must contain:
#    Cropped_XX/track_table_*.mat
#    Cropped_XX/segmentation_info_*.mat
#    Output_Segmentation/Transmission_region_XX/Transmission_YY_masks.tiff
#    clone_kmeans_id.mat
DRUG_DIRS = {
    'naive':   '/projects/b1042/GoyalLab/sohini/drug_response_morphology/raw_data/naive',
    'vem_1uM': '/projects/b1042/GoyalLab/sohini/drug_response_morphology/raw_data/vem_1uM',
    'vem_1uM_48hrsbefore': '/projects/b1042/GoyalLab/sohini/drug_response_morphology/raw_data/vem_1uM_48hrsbefore',
    'vem_1uM_144hrsbefore': '/projects/b1042/GoyalLab/sohini/drug_response_morphology/raw_data/vem_1uM_144hrsbefore',
    'gem_2.5nM': '/projects/b1042/GoyalLab/sohini/drug_response_morphology/raw_data/gem_2.5nM',
    'tram_6nM': '/projects/b1042/GoyalLab/sohini/drug_response_morphology/raw_data/tram_6nM'
}

#  Frame (1-indexed) each condition's drug was actually added on. 1 for
#  most conditions. Use a later frame only for a condition that starts
#  imaging BEFORE day 0 (a pre-treatment baseline) - see
#  pipeline/append_labels.py for how this controls label pairing.
#  Every DRUG_DIRS key needs an entry here (main.py asserts this).
DAY0_FRAMES = {
    'naive':            1,
    'vem_1uM':          1,
    'vem_1uM_48hrsbefore':  3,   # imaging starts 2 days before the drug is added on frame 3
    'vem_1uM_144hrsbefore': 7,   # imaging starts 6 days before the drug is added on frame 7
    'gem_2.5nM':        1,
    'tram_6nM':         1,
}

#  Each condition's own slow-vs-fast proliferator k_label split. The
#  upstream k-means clustering that produces k_label is fit independently
#  per condition, so which cluster IDs mean "slow" vs "fast" can genuinely
    'naive':                 {'slow': [1, 2], 'fast': [3, 4, 5, 6>
    'vem_1uM':               {'slow': [1, 2], 'fast': [3, 4, 5, 6>
    'vem_1uM_48hrsbefore':   {'slow': [1, 2], 'fast': [3, 4, 5, 6>
    'vem_1uM_144hrsbefore':  {'slow': [1],    'fast': [2, 3, 4, 5>
    'gem_2.5nM':             {'slow': [1, 2], 'fast': [3, 4, 5, 6>
    'tram_6nM':              {'slow': [1],    'fast': [2, 3, 4, 5>
#  differ condition to condition (and for a repeat run vs. its original -
#  see REPEAT_CONDITIONS below). Every downstream analysis reads this one
#  copy (via shared/classify.py's load_central_prolif_scheme()) instead of
#  keeping its own - process_imaging_data itself never uses this; it only
#  writes raw m_label/k_label (see main.py).
#
#  VALUES BELOW ARE UNVERIFIED PLACEHOLDERS - confirm each condition's
#  true mapping (against that condition's own k-means fit) before
#  trusting any result that depends on slow vs. fast classification.
PROLIF_K_LABELS_BY_CONDITION = {
    'naive':                        {'slow': [1, 2],    'fast': [3, 4, 5, 6]},
    'naive_repeat':                 {'slow': [1, 2],    'fast': [3, 4, 5, 6]},
    'vem_1uM':                      {'slow': [1, 2],    'fast': [3, 4, 5, 6]},
    'vem_1uM_repeat':               {'slow': [1, 2, 3], 'fast': [4, 5, 6]},
    'vem_1uM_48hrsbefore':          {'slow': [1, 2],    'fast': [3, 4, 5, 6]},
    'vem_1uM_48hrsbefore_repeat':   {'slow': [1, 2],    'fast': [3, 4, 5, 6]},
    'vem_1uM_144hrsbefore':         {'slow': [1],       'fast': [2, 3, 4, 5, 6]},
    'vem_1uM_144hrsbefore_repeat':  {'slow': [1],       'fast': [2, 3, 4, 5, 6]},
    'gem_2.5nM':                    {'slow': [1, 2],    'fast': [3, 4, 5, 6]},
    'gem_2.5nM_repeat':             {'slow': [1],       'fast': [2, 3, 4, 5, 6]},
    'tram_6nM':                     {'slow': [1],       'fast': [2, 3, 4, 5, 6]},
    'tram_6nM_repeat':              {'slow': [1, 2],    'fast': [3, 4, 5, 6]},

}

#  Repeat experiments: list a condition here once its own
#  '{condition}_repeat' raw folder exists on disk. DRUG_DIRS/DAY0_FRAMES
#  entries for it are derived automatically just below - but
#  PROLIF_K_LABELS_BY_CONDITION is NOT (a repeat's k-means fit can map
#  slow/fast differently than the original's), so add its own explicit
#  entry above too, e.g.:
#    PROLIF_K_LABELS_BY_CONDITION['vem_1uM_144hrsbefore_repeat'] = {'slow': [...], 'fast': [...]}
#  (the loop below fails loudly if you forget).
REPEAT_CONDITIONS = ['naive', 'vem_1uM', 'vem_uM_48hrsbefore', 'vem_1uM_144hrsbefore', 'gem_2.5nM', 'tram_6nM']   # e.g. ['vem_1uM_144hrsbefore'] once that folder exists

# ============================================================
#  Below this line: derived from the above - no need to edit by hand.
# ============================================================

for _drug in REPEAT_CONDITIONS:
    assert _drug in DRUG_DIRS, f"REPEAT_CONDITIONS entry {_drug!r} isn't itself a registered condition in DRUG_DIRS"
    DRUG_DIRS[f'{_drug}_repeat']   = f'{DRUG_DIRS[_drug]}_repeat'
    DAY0_FRAMES[f'{_drug}_repeat'] = DAY0_FRAMES[_drug]
    assert f'{_drug}_repeat' in PROLIF_K_LABELS_BY_CONDITION, (
        f"REPEAT_CONDITIONS entry {_drug!r} has no explicit {_drug + '_repeat'!r} entry in "
        f"PROLIF_K_LABELS_BY_CONDITION - a repeat run's k-means clustering is refit independently, "
        f"so its slow/fast scheme can differ from the original's and must be confirmed and added "
        f"explicitly, not copied"
    )

PROCESSED_DATA_DIR = 'processed_data/'
COMBINED_MASKS_DIR = os.path.join(PROCESSED_DATA_DIR, 'combined_masks')

N_JOBS    = 16
BUFFER    = 2
IMG_SIZE  = 2501

#  No frame cutoff here - every analysis caps its own frame range
#  explicitly instead (frames beyond ~13 get unreliable from crowding,
#  but which frames are trustworthy enough is specific to each analysis).
