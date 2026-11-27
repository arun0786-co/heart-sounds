"""Scores from the George B. Moody PhysioNet Challenge 2022.

Murmur: weighted accuracy over Present / Unknown / Absent. A correct
Present counts 5, a correct Unknown 3, a correct Absent 1, so missing a
murmur costs far more than a false alarm.

Outcome: mean cost per patient of screening with the algorithm, sending
everyone it flags to an expert, treating true positives and paying for
the missed ones.

https://moody-challenge.physionet.org/2022/
"""

import numpy as np

MURMUR = ("Present", "Unknown", "Absent")
OUTCOME = ("Abnormal", "Normal")


def confusion(truth, pred, classes):
    """m[i, j] = number with prediction classes[i] and label classes[j]."""
    idx = {c: k for k, c in enumerate(classes)}
    m = np.zeros((len(classes), len(classes)), int)
    for t, p in zip(truth, pred):
        m[idx[p], idx[t]] += 1
    return m


def murmur_score(truth, pred):
    m = confusion(truth, pred, MURMUR)
    w = np.array([5, 3, 1])
    return float((w * np.diag(m)).sum() / (w * m.sum(axis=0)).sum())


def outcome_accuracy(truth, pred):
    m = confusion(truth, pred, OUTCOME)
    tp, fp, fn, tn = m[0, 0], m[0, 1], m[1, 0], m[1, 1]
    return float((5 * tp + tn) / (5 * (tp + fn) + (fp + tn)))


def _expert(s, t):
    r = s / t
    return (25 + 397 * r - 1718 * r**2 + 11296 * r**4) * t


def outcome_cost(truth, pred):
    """Mean cost per patient (lower is better)."""
    m = confusion(truth, pred, OUTCOME)
    tp, fp, fn, tn = m[0, 0], m[0, 1], m[1, 0], m[1, 1]
    n = tp + fp + fn + tn
    total = 10 * n + _expert(tp + fp, n) + 10000 * tp + 50000 * fn
    return float(total / n)
