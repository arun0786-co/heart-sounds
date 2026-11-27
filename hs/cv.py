"""Patient-level folds. All recordings of a patient stay in one fold, and
folds keep the murmur x outcome mix of the whole set."""

import numpy as np
from sklearn.model_selection import StratifiedKFold


def folds(ps, k=5, seed=0):
    strata = [p["murmur"] + "/" + p["outcome"] for p in ps]
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(ps)), strata))
