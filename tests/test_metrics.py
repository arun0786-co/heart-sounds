import pytest

from hs.metrics import murmur_score, outcome_accuracy, outcome_cost


def test_murmur_perfect():
    t = ["Present", "Unknown", "Absent", "Absent"]
    assert murmur_score(t, t) == 1.0


def test_murmur_weights():
    # one present missed, one absent right: 1 / (5 + 1)
    assert murmur_score(["Present", "Absent"], ["Absent", "Absent"]) == pytest.approx(1 / 6)
    # one present right, one absent flagged: 5 / (5 + 1)
    assert murmur_score(["Present", "Absent"], ["Present", "Present"]) == pytest.approx(5 / 6)


def test_outcome_accuracy():
    assert outcome_accuracy(["Abnormal", "Normal"], ["Normal", "Normal"]) == pytest.approx(1 / 6)


def test_outcome_cost_by_hand():
    # 1 tp, 1 fn, 2 tn: s = 1 referral of t = 4
    t = ["Abnormal", "Abnormal", "Normal", "Normal"]
    p = ["Abnormal", "Normal", "Normal", "Normal"]
    r = 0.25
    expert = (25 + 397 * r - 1718 * r**2 + 11296 * r**4) * 4
    want = (10 * 4 + expert + 10000 + 50000) / 4
    assert outcome_cost(t, p) == pytest.approx(want)


def test_missing_costs_more_than_referring():
    t = ["Abnormal", "Normal", "Normal", "Normal"]
    refer_all = outcome_cost(t, ["Abnormal"] * 4)
    refer_none = outcome_cost(t, ["Normal"] * 4)
    assert refer_all < refer_none
