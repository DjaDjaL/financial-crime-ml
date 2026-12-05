"""Statistics used across the project: binomial intervals, rule of three, cluster bootstrap."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import stats


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided binomial interval for k events out of n."""
    lo = 0.0 if k == 0 else stats.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def zero_event_upper_bound(n: int, alpha: float = 0.05) -> float:
    """Exact one-sided upper bound when 0 events are seen in n trials: 1 - alpha**(1/n)."""
    return float(1 - alpha ** (1 / n))


def rule_of_three_sample_size(p_max: float) -> int:
    """Sample size so that 0 events in n bounds the rate below p_max at ~95 % (n ~ 3 / p)."""
    return int(np.ceil(3 / p_max))


def cluster_bootstrap(
    groups: np.ndarray,
    stat: Callable[[np.ndarray], float],
    n_boot: int = 1000,
    seed: int = 0,
) -> np.ndarray:
    """Resample whole groups (e.g. customers) with replacement; `stat` receives row indices.

    Why whole groups: transactions of the same customer are correlated (same habits, same fraud episode).
    Resampling single rows would treat them as independent and give confidence intervals that are too narrow.

    Implementation (vectorised, so it scales to ~10^5 groups): rows are sorted by group once; each group is then
    a contiguous slice [start, start + count) of that order. A resample draws group numbers, and the row indices
    are rebuilt with np.repeat instead of a Python loop over groups (the first version scanned all rows for every
    group, which is quadratic: hours on the IEEE test month).
    """
    rng = np.random.default_rng(seed)
    _, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")  # row indices sorted by group
    counts = np.bincount(inv)  # rows per group
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])  # where each group starts in `order`
    n_groups = len(counts)
    out = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, n_groups, n_groups)  # groups drawn with replacement
        sizes = counts[pick]
        # position of every drawn row inside its group: 0..size-1, concatenated over the drawn groups
        offsets = np.arange(sizes.sum()) - np.repeat(np.cumsum(sizes) - sizes, sizes)
        idx = order[np.repeat(starts[pick], sizes) + offsets]
        out[b] = stat(idx)
    return out
