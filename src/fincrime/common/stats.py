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
    """Resample whole groups (e.g. customers) with replacement; `stat` receives row indices."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    rows_by_group = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    out = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([rows_by_group[g] for g in pick])
        out[b] = stat(idx)
    return out
