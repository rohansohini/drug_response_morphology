import os

##############################################################
# DRUG_DIRS — edit this to point at wherever each drug
# condition's raw data actually lives on disk. Each directory
# must contain:
#   Cropped_XX/track_table_*.mat
#   Cropped_XX/segmentation_info_*.mat
#   Output_Segmentation/Transmission_region_XX/Transmission_YY_masks.tiff
#   clone_kmeans_id.mat
##############################################################

DRUG_DIRS = {
    'naive':   '/projects/b1042/GoyalLab/sohini/drug_response_morphology/raw_data/naive',
    'vem_1uM': '/projects/b1042/GoyalLab/sohini/drug_response_morphology/raw_data/vem_1uM',
    'vem_1uM_48hrsbefore': '/projects/b1042/GoyalLab/sohini/drug_response_morphology/raw_data/vem_1uM_48hrsbefore',
    'vem_1uM_144hrsbefore': '/projects/b1042/GoyalLab/sohini/drug_response_morphology/raw_data/vem_1uM_144hrsbefore',
    'gem_2.5nM': '/projects/b1042/GoyalLab/sohini/drug_response_morphology/raw_data/gem_2.5nM',
    'tram_6nM': '/projects/b1042/GoyalLab/sohini/drug_response_morphology/raw_data/tram_6nM'
}

##############################################################
# DAY0_FRAMES — the frame number (1-indexed) each condition's
# drug was actually added on. Most conditions image starting
# exactly at day 0, so DAY0_FRAMES is 1 for them - but some
# start imaging before the drug is added (e.g. a
# 48-hours-before-treatment baseline), in which case
# clone_kmeans_id.mat's lineage classification only begins at
# that later frame, not frame 1 (see pipeline/append_labels.py
# for exactly how this controls pairing labels to lineages).
# EVERY key in DRUG_DIRS must have a matching entry here -
# main.py asserts this and fails loudly if one's missing, since
# getting day0_frame wrong silently mis-labels cells rather
# than erroring.
##############################################################

DAY0_FRAMES = {
    'naive':            1,
    'vem_1uM':          1,
    'vem_1uM_48hrsbefore':  3,   # imaging starts 2 days before the drug is added on frame 3
    'vem_1uM_144hrsbefore': 7,   # imaging starts 6 days before the drug is added on frame 7
    'gem_2.5nM':        1,
    'tram_6nM':         1,
}

##############################################################
# PROLIF_K_LABELS_BY_CONDITION — this is the one central place every
# downstream analysis's own config.py reads its slow-vs-fast
# proliferator k_label scheme from (via shared/classify.py's
# load_central_prolif_scheme()), keyed by the SAME canonical condition
# names as DRUG_DIRS/DAY0_FRAMES above. process_imaging_data itself
# never computes a subclass (it only ever writes raw m_label/k_label,
# see main.py) - this dict has zero effect on anything process_imaging_data
# does; it's registered here purely so the same condition's scheme can't
# silently drift into two different copies across the analyses that
# happen to share it (e.g. analyses/01_naive_vs_vem and
# analyses/05_vem_full_timecourse both use 'vem_1uM').
#
# The values below are placeholders, copied from this repo's old flat
# scheme - CONFIRM each condition's own true mapping (e.g. against that
# condition's own k-means fit / whoever set up the clustering) before
# trusting results that depend on slow vs. fast proliferator
# classification.
##############################################################

PROLIF_K_LABELS_BY_CONDITION = {
    'naive':                {'slow': [1, 2], 'fast': [3, 4, 5, 6]},
    'vem_1uM':               {'slow': [1, 2], 'fast': [3, 4, 5, 6]},
    'vem_1uM_48hrsbefore':   {'slow': [1, 2], 'fast': [3, 4, 5, 6]},
    'vem_1uM_144hrsbefore':  {'slow': [1, 2], 'fast': [3, 4, 5, 6]},
    'gem_2.5nM':             {'slow': [1, 2], 'fast': [3, 4, 5, 6]},
    'tram_6nM':              {'slow': [1, 2], 'fast': [3, 4, 5, 6]},
}

##############################################################
# REPEAT_CONDITIONS — repeat experiments, labeled identically to their
# original condition plus the suffix '_repeat' (both the raw folder
# name AND this list's own entries use the ORIGINAL, un-suffixed
# name - the '_repeat' entries below are derived mechanically, not
# hand-duplicated, so there's only ever one place that spells out a
# repeat's actual path/day0_frame). List a condition here only once its
# own '{condition}_repeat' raw folder actually exists on disk -
# main.py's existing per-drug skip-if-already-processed logic handles
# everything else; nothing elsewhere needs to change to add one.
##############################################################

REPEAT_CONDITIONS = []   # e.g. ['vem_1uM_144hrsbefore'] once that folder exists
# once a real entry is added above, PROLIF_K_LABELS_BY_CONDITION also
# needs its own explicit '{condition}_repeat' entry (see the assert
# below) - e.g.:
#   PROLIF_K_LABELS_BY_CONDITION['vem_1uM_144hrsbefore_repeat'] = {'slow': [...], 'fast': [...]}

for _drug in REPEAT_CONDITIONS:
    assert _drug in DRUG_DIRS, f"REPEAT_CONDITIONS entry {_drug!r} isn't itself a registered condition in DRUG_DIRS"
    DRUG_DIRS[f'{_drug}_repeat']   = f'{DRUG_DIRS[_drug]}_repeat'
    DAY0_FRAMES[f'{_drug}_repeat'] = DAY0_FRAMES[_drug]
    # UNLIKE DRUG_DIRS/DAY0_FRAMES just above, a repeat's slow/fast
    # k_label scheme is NOT derived from its original's - the upstream
    # k-means clustering that produces k_label is refit independently
    # for a repeat run, and its slow/fast cluster-ID mapping can
    # genuinely differ from the original run's (confirmed directly).
    # Silently copying the original's scheme here would risk applying
    # the wrong slow/fast split to an entire repeat experiment's cells
    # without anyone noticing - so this requires an explicit, separate
    # '{condition}_repeat' entry above instead, and fails loudly if one
    # is missing rather than falling back to the original's scheme.
    assert f'{_drug}_repeat' in PROLIF_K_LABELS_BY_CONDITION, (
        f"REPEAT_CONDITIONS entry {_drug!r} has no explicit {_drug + '_repeat'!r} entry in "
        f"PROLIF_K_LABELS_BY_CONDITION - a repeat run's k-means clustering is refit independently, "
        f"so its slow/fast scheme can differ from the original's and must be confirmed and added "
        f"explicitly, not copied"
    )

##############################################################

PROCESSED_DATA_DIR = 'processed_data/'
COMBINED_MASKS_DIR = os.path.join(PROCESSED_DATA_DIR, 'combined_masks')

N_JOBS    = 16
BUFFER    = 2
IMG_SIZE  = 2501

# No frame cutoff here - every available raw frame is processed for
# every condition. Frames beyond ~13 are known to get unreliable (heavy
# overcrowding from repeated division), but which frames are actually
# trustworthy enough to use is a judgment call specific to what each
# downstream analysis is asking - so each analysis's own config decides
# its own frame range explicitly, rather than this shared pipeline
# silently excluding data every analysis might not want excluded.
