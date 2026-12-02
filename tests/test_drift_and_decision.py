import numpy as np

from fincrime.common.drift import psi
from fincrime.common.metrics import recall_at_alert_rate
from fincrime.fraud.decision import accept_vs_block_threshold


def test_psi_zero_when_same_and_positive_when_shifted():
    rng = np.random.default_rng(0)
    x = rng.normal(size=10_000)
    assert psi(x, x) < 1e-9
    assert psi(x, x + 1.0) > 0.25


def test_threshold_equalises_costs():
    p = accept_vs_block_threshold(amount=100.0, false_block_cost=20.0)
    assert abs(p * 100 - (1 - p) * 20) < 1e-9


def test_recall_at_alert_rate():
    y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    s = np.array([0.9, 0.1, 0.2, 0.3, 0, 0, 0, 0, 0, 0])
    assert recall_at_alert_rate(y, s, rate=0.1) == 0.5
