import numpy as np
import pandas as pd

###### shared/morphology_predicts_fate.py's knn_prediction_permutation_test
#  was built for analyses/03_vem_pretreatment, where each frame-1 cell's
#  eventual fate is a MIXTURE across several day-0 descendants (a
#  fraction per subclass, summing to 1). vem_1uM's own founders have no
#  such ambiguity (day0_frame == 1, so there's no pre-day-0 branching to
#  average over - see config.py's own comment) - each founder has
#  exactly ONE hard subclass. one_hot_mixture() reshapes that single
#  label into the same (n, n_categories) "mixture matrix" shape the
#  existing, already-debugged permutation test expects, so it can be
#  reused as-is rather than writing a new statistical test from scratch.

CATEGORIES = ['dying', 'persisting', 'slow_prolif', 'fast_prolif']


def one_hot_mixture(subclass: pd.Series, categories: list[str] = CATEGORIES) -> np.ndarray:
    '''
    One-hot encode a Series of hard subclass labels into a mixture
    matrix: one row per cell, one column per category, a single 1 in the
    column matching that cell's own subclass and 0 elsewhere.

    Inputs:
        subclass:   (n,) subclass label per cell - every value must be in
                    `categories` (not NaN, not some other string)
        categories: column order - defaults to CATEGORIES (dying,
                    persisting, slow_prolif, fast_prolif), matching
                    shared/classify.py's classify_subclass() output and
                    shared/lineage_fate.py's SUBCLASSES order
    Outputs:
        mixture: (n, len(categories)) float array - mixture[i, j] is 1.0
                 if subclass.iloc[i] == categories[j], else 0.0
    '''
    subclass = pd.Series(subclass).reset_index(drop=True)

    unknown = set(subclass.unique()) - set(categories)
    assert not unknown, (
        f"subclass value(s) {sorted(unknown)} aren't in categories {categories} - "
        f"every cell must already have a single resolved hard subclass before one-hot encoding"
    )

    n = len(subclass)
    mixture = np.zeros((n, len(categories)), dtype=float)
    for col, category in enumerate(categories):
        mixture[:, col] = (subclass == category).to_numpy(dtype=float)

    # exactly one 1 and the rest 0 per row, by construction - a defensive
    # check anyway, since knn_prediction_permutation_test silently
    # produces a meaningless result (not an error) if fed a row that
    # isn't a real mixture
    row_sums = mixture.sum(axis=1)
    assert np.allclose(row_sums, 1.0), (
        "every row of a one-hot mixture must sum to exactly 1 - got row sum(s) "
        f"{sorted(set(row_sums.tolist())) if n <= 20 else '(too many to list)'}"
    )

    return mixture
