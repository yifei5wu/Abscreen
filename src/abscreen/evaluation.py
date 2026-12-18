"""Validation utilities: bootstrap CIs and similarity-grouped cross-validation.

Random K-fold on protein data leaks near-duplicate sequences across folds and
inflates metrics. ``cluster_sequences`` + ``grouped_folds`` keep similar
sequences in the same fold (a light-weight stand-in for MMseqs2/CD-HIT).
"""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def _kmers(seq: str, k: int = 3) -> set:
    return {seq[i : i + k] for i in range(max(len(seq) - k + 1, 1))}


def cluster_sequences(seqs: Sequence[str], threshold: float = 0.5, k: int = 3) -> np.ndarray:
    """Greedy single-linkage clustering on k-mer Jaccard similarity.

    Returns an integer cluster id per sequence. O(n^2); fine for n of a few thousand.
    """
    sets = [_kmers(s, k) for s in seqs]
    parent = list(range(len(sets)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            inter = len(sets[i] & sets[j])
            if inter and inter / len(sets[i] | sets[j]) >= threshold:
                parent[find(i)] = find(j)
    roots = {r: n for n, r in enumerate(sorted({find(i) for i in range(len(sets))}))}
    return np.array([roots[find(i)] for i in range(len(sets))])


def grouped_folds(
    groups: Sequence[int], n_splits: int = 5, seed: int = 0
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """(train_idx, test_idx) pairs where every group lands in exactly one test fold."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    if len(uniq) < n_splits:
        raise ValueError(f"need at least {n_splits} groups, got {len(uniq)}")
    rng = np.random.default_rng(seed)
    sizes = {g: int((groups == g).sum()) for g in uniq}
    order = sorted(uniq, key=lambda g: (-sizes[g], rng.random()))
    loads = [0] * n_splits
    assign: Dict[int, int] = {}
    for g in order:  # largest-first into the lightest fold
        f = int(np.argmin(loads))
        assign[g] = f
        loads[f] += sizes[g]
    fold_of = np.array([assign[g] for g in groups])
    return [(np.where(fold_of != f)[0], np.where(fold_of == f)[0]) for f in range(n_splits)]


def bootstrap_ci(
    metric: Callable[[np.ndarray, np.ndarray], float],
    y_true: Sequence[float],
    y_score: Sequence[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Return (point estimate, lower, upper) with a percentile bootstrap."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    rng = np.random.default_rng(seed)
    point = float(metric(y_true, y_score))
    vals = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            vals.append(float(metric(y_true[idx], y_score[idx])))
        except ValueError:  # e.g. resample with a single class
            continue
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def auc(y_true, y_score) -> float:
    return float(roc_auc_score(y_true, y_score))


def spearman(y_true, y_score) -> float:
    return float(spearmanr(y_true, y_score).correlation)


def expected_calibration_error(y_true, prob, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true, float)
    prob = np.asarray(prob, float)
    bins = np.minimum((prob * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y_true[m].mean() - prob[m].mean())
    return float(ece)
