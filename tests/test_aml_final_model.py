"""Helpers of the final model (fincrime.aml.final_model): sampling, calibration measures, per-alert reasons."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from fincrime.aml import final_model as fm


def test_brier_and_calibration_error():
    y = np.array([0, 0, 1, 1])
    assert fm.brier(y, np.array([0, 0, 1, 1])) == 0.0
    assert fm.brier(y, np.full(4, 0.5)) == pytest.approx(0.25)
    # perfectly calibrated by construction: in each bin the observed rate equals the predicted value
    p = np.r_[np.full(1000, 0.2), np.full(1000, 0.6)]
    y2 = np.r_[np.arange(1000) < 200, np.arange(1000) < 600].astype(int)
    assert fm.expected_calibration_error(y2, p) == pytest.approx(0.0, abs=1e-12)
    assert fm.expected_calibration_error(y2, np.clip(p * 2, 0, 1)) > 0.2  # over-confident -> large error


def test_calibration_table_bins():
    t = fm.calibration_table(np.array([0, 1, 0, 1]), np.array([0.0005, 0.0005, 0.3, 0.9]))
    assert t["rows"].sum() == 4
    assert t.loc["[0, 0.001)", "observed_rate"] == 0.5


def test_top_reasons_keeps_positive_contributions_only():
    contrib = np.array([[0.5, -1.0, 2.0, 0.1], [-0.2, -0.3, -0.1, 0.0]])  # last column = base value
    values = pd.DataFrame({"a": [1.0, 2.0], "b": ["ACH", "Wire"], "c": [np.nan, 3.0]})
    out = [json.loads(s) for s in fm.top_reasons(contrib, ["a", "b", "c"], values, k=2)]
    assert [r["feature"] for r in out[0]] == ["c", "a"] and out[0][0]["value"] is None
    assert out[1] == []  # nothing pushed the score up


def test_sample_parquet_keeps_all_positives(tmp_path):
    pytest.importorskip("pyarrow")
    n = 20_000
    df = pd.DataFrame({"x": np.arange(n, dtype=float), "is_laundering": (np.arange(n) % 100 == 0).astype(int)})
    df.to_parquet(tmp_path / "t.parquet")
    s1 = fm.sample_parquet(str(tmp_path / "t.parquet"), ["x"], {}, neg_rate=0.1, seed=1)
    s2 = fm.sample_parquet(str(tmp_path / "t.parquet"), ["x"], {}, neg_rate=0.1, seed=1)
    assert s1["is_laundering"].sum() == 200  # every positive kept
    assert 0.08 < (s1["is_laundering"] == 0).sum() / (n - 200) < 0.12  # about 10 % of the rest
    assert s1.equals(s2)  # same seed, same sample
