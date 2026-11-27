"""Fixed answers and a gradient boosting model on hand-made features,
scored with 5-fold patient-level cross-validation repeated over seeds.

Patient features: mean and max of each recording feature over the
patient's recordings, the number of recordings, and age, sex, height,
weight, pregnancy. A class is picked by the largest weighted probability
(5, 3, 1 for Present, Unknown, Absent; 5, 1 for Abnormal, Normal), the
same weights the scores use.

usage: python -m hs.baseline data/features.npz [seeds]
"""

import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from hs.cv import folds
from hs.data import patients
from hs.metrics import MURMUR, OUTCOME, murmur_score, outcome_cost

AGES = ("Neonate", "Infant", "Child", "Adolescent", "Young Adult")


def patient_matrix(ps, npz):
    d = np.load(npz)
    X, pid = d["X"], d["pid"]
    rows = []
    for p in ps:
        r = X[pid == p["id"]]
        age = [float(p["age"] == a) for a in AGES]
        demo = age + [float(p["sex"] == "Female"), p["height"], p["weight"], float(p["pregnant"]), len(r)]
        rows.append(np.concatenate([r.mean(0), r.max(0), demo]))
    return np.array(rows)


def weighted_pick(prob, classes, weights):
    return [classes[i] for i in np.argmax(prob * np.array(weights), axis=1)]


def model():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          l2_regularization=1.0, random_state=0)


def run_seed(ps, X, seed):
    ym = np.array([p["murmur"] for p in ps])
    yo = np.array([p["outcome"] for p in ps])
    pm = np.empty(len(ps), object)
    po = np.empty(len(ps), object)
    for tr, te in folds(ps, seed=seed):
        m = model().fit(X[tr], ym[tr])
        prob = m.predict_proba(X[te])[:, [list(m.classes_).index(c) for c in MURMUR]]
        pm[te] = weighted_pick(prob, MURMUR, (5, 3, 1))
        o = model().fit(X[tr], yo[tr])
        prob = o.predict_proba(X[te])[:, [list(o.classes_).index(c) for c in OUTCOME]]
        po[te] = weighted_pick(prob, OUTCOME, (5, 1))
    return murmur_score(ym, pm), outcome_cost(yo, po)


def main(npz, seeds=5):
    ps = patients()
    ym = [p["murmur"] for p in ps]
    yo = [p["outcome"] for p in ps]
    print("fixed answers")
    for c in MURMUR:
        print(f"  murmur all {c:8s} {murmur_score(ym, [c] * len(ps)):.3f}")
    for c in OUTCOME:
        print(f"  outcome all {c:8s} cost {outcome_cost(yo, [c] * len(ps)):.0f}")
    X = patient_matrix(ps, npz)
    res = np.array([run_seed(ps, X, s) for s in range(int(seeds))])
    print(f"gradient boosting, {int(seeds)} seeds x 5 folds")
    print(f"  murmur score {res[:, 0].mean():.3f} +- {res[:, 0].std():.3f}")
    print(f"  outcome cost {res[:, 1].mean():.0f} +- {res[:, 1].std():.0f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
