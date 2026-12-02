"""Business metrics: recall at a fixed alert budget."""

from __future__ import annotations

import numpy as np


def recall_at_alert_rate(y: np.ndarray, score: np.ndarray, rate: float = 0.01) -> float:
    """Share of positives captured in the top `rate` share of scores."""
    k = max(1, int(np.floor(rate * len(score))))
    top = np.argsort(-score)[:k]
    return float(y[top].sum() / max(1, y.sum()))
