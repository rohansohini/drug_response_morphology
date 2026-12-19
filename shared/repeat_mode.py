import os

'''
A single, repo-wide opt-in toggle for re-running any analysis against a
repeat experiment's data instead of the original run's - a repeat is
assumed to be labeled identically to its original condition, plus the
suffix '_repeat' (same raw folder naming in process_imaging_data's own
config.DRUG_DIRS, same {drug}_metadata.csv naming downstream).

Off by default, so every existing run/test behaves exactly as before
this module existed unless REPEAT_RUN=1 is set in the environment -
each analysis's own config.py applies repeat_drug()/repeat_output_dir()
to its own condition/drug names and OUTPUT_DIR right after defining
them, so the rest of that analysis's code (main.py, select_cells.py,
notebooks) never needs to know repeat mode exists at all - it just
reads config.* as always.
'''

REPEAT_SUFFIX = '_repeat'


def is_repeat_run() -> bool:
    '''Whether REPEAT_RUN=1 is set in the environment - the one switch every analysis's config.py checks.'''
    return os.environ.get('REPEAT_RUN') == '1'


def repeat_drug(drug: str) -> str:
    '''
    A drug/condition name, unchanged - or with REPEAT_SUFFIX appended,
    if repeat mode is on. Apply this to every drug-name string an
    analysis's config.py defines (a bare DRUG, a CONDITIONS list, or
    each 'drug' field in a CONDITIONS/TREE_DATASETS dict-of-dicts).
    '''
    return f'{drug}{REPEAT_SUFFIX}' if is_repeat_run() else drug


def repeat_output_dir(output_dir: str) -> str:
    '''
    An analysis's own OUTPUT_DIR, unchanged - or redirected to a
    sibling directory (same suffix), if repeat mode is on. Apply this
    AFTER repeat_drug() above but BEFORE any other OUTPUT_DIR-derived
    constants (MASKS_DIR, CAJAL_OUTPUT_DIR, ...) are computed, since
    those are plain strings fixed at import time, not live references -
    this is what actually keeps a repeat run's output from overwriting
    the original's, including for analyses whose per-condition output
    subtrees are keyed by CONDITION NAME rather than by drug name (so
    repeat_drug() alone wouldn't change their output path at all).
    '''
    return f'{output_dir}{REPEAT_SUFFIX}' if is_repeat_run() else output_dir
