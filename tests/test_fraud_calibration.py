"""Tests for step 5 of project 2A: calibration measures and calibrators.

What must hold: the measures recognise a calibrated score and a distorted one; calibrators keep the ORDER of the
scores (so step-4 rankings are unchanged); the choice by time inside validation fixes an over-confident model.
"""

import numpy as np

from fincrime.fraud.calibration import (
    Calibrator,
    brier,
    choose_calibrator,
    expected_calibration_error,
    reliability_table,
)


def _sample(n=40_000, seed=0):
    rng = np.random.default_rng(seed)
    q = 1 / (1 + np.exp(-rng.normal(-3.5, 1.2, n)))  # true fraud probability, ~4 % on average
    y = (rng.random(n) < q).astype(int)
    return q, y


def test_reliability_bins_have_equal_size_and_detect_distortion():
    q, y = _sample()
    table = reliability_table(y, q)
    assert len(table) == 10 and table["n"].nunique() == 1  # 4,000 rows per bin
    over = 1 / (1 + np.exp(-3 * np.log(q / (1 - q))))  # same order, pushed towards 0 and 1
    assert expected_calibration_error(y, q) < 0.005
    assert expected_calibration_error(y, over) > 2 * expected_calibration_error(y, q)
    top = reliability_table(y, q, top_share=0.05)
    assert top["n"].sum() == 2_000 and top["min_score"].min() >= np.quantile(q, 0.95) - 1e-12


def test_calibrators_keep_the_order():
    q, y = _sample()
    raw = q**2
    for kind in ("platt", "isotonic"):
        p = Calibrator(kind).fit(raw, y).transform(raw)
        order = np.argsort(raw)
        assert np.all(np.diff(p[order]) >= -1e-12), kind  # non-decreasing in the raw score
    assert np.array_equal(Calibrator("none").fit(raw, y).transform(raw), raw)


def test_choice_by_time_fixes_an_overconfident_model():
    q, y = _sample()
    raw = 1 / (1 + np.exp(-3 * np.log(q / (1 - q))))
    day = np.repeat(np.arange(124, 151), len(q) // 27 + 1)[: len(q)]
    chosen, table, oof = choose_calibrator(raw, y, day)
    assert chosen != "none"
    assert brier(y, oof) < brier(y, raw)
    assert set(table.index) == {"none", "platt", "isotonic"}
