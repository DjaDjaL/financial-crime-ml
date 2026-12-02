"""Cost-based accept / review / block policy on calibrated probabilities."""

from __future__ import annotations


def accept_vs_block_threshold(amount: float, false_block_cost: float) -> float:
    """p* where accepting (p*M) and blocking ((1-p)*c) have equal expected cost."""
    return false_block_cost / (amount + false_block_cost)


# TODO: grid search of (t_low, t_high) on validation under daily review capacity;
# sensitivity of thresholds and cost to unit costs x0.5 / x2.
