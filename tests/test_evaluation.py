import numpy as np
import pytest

from abscreen.evaluation import (
    auc,
    bootstrap_ci,
    cluster_sequences,
    expected_calibration_error,
    grouped_folds,
    spearman,
)


def test_clusters_group_near_duplicates():
    a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"
    b = a[:-1] + "A"  # near duplicate
    c = "GGGGSGGGGSGGGGSPPPPWWWWHHHHDDDDEEE"
    ids = cluster_sequences([a, b, c], threshold=0.5)
    assert ids[0] == ids[1] != ids[2]


def test_grouped_folds_never_split_a_group():
    groups = np.repeat(np.arange(20), 3)
    for train, test in grouped_folds(groups, n_splits=5, seed=1):
        assert not set(groups[train]) & set(groups[test])
    all_test = np.concatenate([t for _, t in grouped_folds(groups, 5)])
    assert sorted(all_test) == list(range(len(groups)))


def test_grouped_folds_requires_enough_groups():
    with pytest.raises(ValueError):
        grouped_folds([0, 0, 1], n_splits=5)


def test_bootstrap_ci_contains_point_and_is_ordered():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = y + rng.normal(0, 0.8, 300)
    p, lo, hi = bootstrap_ci(auc, y, s, n_boot=200)
    assert lo <= p <= hi
    assert 0.5 < lo
    _, lo2, hi2 = bootstrap_ci(spearman, y, s, n_boot=200)
    assert lo2 < hi2


def test_ece_perfect_and_bad():
    y = np.array([0, 0, 1, 1])
    assert expected_calibration_error(y, np.array([0.0, 0.0, 1.0, 1.0])) == 0.0
    assert expected_calibration_error(y, np.array([1.0, 1.0, 0.0, 0.0])) == 1.0
