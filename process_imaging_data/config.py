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

for _drug in REPEAT_CONDITIONS:
    assert _drug in DRUG_DIRS, f"REPEAT_CONDITIONS entry {_drug!r} isn't itself a registered condition in DRUG_DIRS"
    DRUG_DIRS[f'{_drug}_repeat']   = f'{DRUG_DIRS[_drug]}_repeat'
    DAY0_FRAMES[f'{_drug}_repeat'] = DAY0_FRAMES[_drug]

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
