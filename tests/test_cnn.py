import numpy as np
import torch

from hs.cnn import WIN, Net, patient_probs_some, pick, rec_label, tune


def test_rec_label():
    p = {"murmur": "Present", "murmur_locations": ["AV", "MV"]}
    assert rec_label(p, "AV") == 0 and rec_label(p, "TV") == -1
    assert rec_label({"murmur": "Unknown"}, "AV") == 1
    assert rec_label({"murmur": "Absent"}, "AV") == 2


def test_patient_probs_max_and_mean():
    rec = np.array([[0.9, 0.1, 0.0], [0.1, 0.3, 0.6], [0.2, 0.2, 0.6]])
    pat = np.array([0, 0, 1])
    p = patient_probs_some(rec, pat, [0, 1], 2)
    assert np.allclose(p[0], [0.9, 0.2, 0.0])
    assert np.allclose(p[1], [0.2, 0.2, 0.6])


def test_pick_and_tune():
    pp = np.array([[0.9, 0.0, 0.1], [0.2, 0.7, 0.1], [0.1, 0.1, 0.8]])
    assert pick(pp, 0.5, 0.5) == ["Present", "Unknown", "Absent"]
    a, b = tune(pp, ["Present", "Unknown", "Absent"])
    assert pick(pp, a, b) == ["Present", "Unknown", "Absent"]


def test_net_shape():
    out = Net(24)(torch.zeros(2, 24, WIN))
    assert out.shape == (2, 3)
