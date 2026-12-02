"""Population stability index (PSI). Thresholds 0.1 / 0.25 are conventions, not laws."""

from __future__ import annotations

import numpy as np


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10, floor: float = 1e-4) -> float:
    """PSI with quantile bins from `expected` (the reference period)."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, floor, None), np.clip(a, floor, None)
    return float(np.sum((a - e) * np.log(a / e)))
