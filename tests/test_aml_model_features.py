"""Model side of project 2B step 3 (fincrime.aml.model_features): leak guard, categories, probability correction,
batch scoring. Runs without Spark or LightGBM."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fincrime.aml import model_features as mf
from fincrime.aml.data import LABEL_COLS
from fincrime.aml.spark_features import BEHAVIOUR_FEATURES


def test_feature_sets_have_no_label_or_identifier():
    for feats in mf.FEATURE_SETS.values():
        mf.check_no_leak(feats)  # must not raise
    for bad in LABEL_COLS + ["from_key", "tx_id", "sender_laundered_in_train"]:
        with pytest.raises(ValueError, match="forbidden"):
            mf.check_no_leak(mf.FULL + [bad])


def test_feature_sets_content():
    assert set(BEHAVIOUR_FEATURES) <= set(mf.FULL)
    assert not set(mf.ARTEFACTS) & set(mf.NO_ARTEFACTS)
    assert set(mf.FULL) - set(mf.NO_ARTEFACTS) == set(mf.ARTEFACTS)
    assert mf.FEATURE_SETS["rules_only"] == mf.RULE_FLAGS and len(mf.RULE_FLAGS) == 5


def test_categories_are_frozen_on_train():
    train = pd.DataFrame({c: ["b", "a", "a"] for c in mf.CATEGORICAL})
    cats = mf.learn_categories(train)
    later = pd.DataFrame({c: ["a", "zzz", "b"] for c in mf.CATEGORICAL})
    out = mf.to_lgbm_frame(later, mf.CATEGORICAL, cats)
    codes = out[mf.CATEGORICAL[0]].cat.codes.tolist()
    assert codes == [0, -1, 1]  # same codes as in training; an unseen level is missing, not a new code


def test_probability_correction_after_negative_subsampling():
    p = np.array([0.01, 0.5, 0.9])
    q = mf.correct_probability(p, 0.05)
    assert q[1] == pytest.approx(0.05 / 1.05)  # odds 1 x 0.05
    assert np.all(np.diff(q) > 0)  # ranking unchanged
    np.testing.assert_allclose(mf.correct_probability(p, 1.0), p)
    # simulation: true rate 1 %; keep all positives and 5 % of negatives -> the corrected mean is back near 1 %
    rng = np.random.default_rng(0)
    y = rng.random(400_000) < 0.01
    keep = y | (rng.random(len(y)) < 0.05)
    p_sample = np.full(keep.sum(), y[keep].mean())
    assert mf.correct_probability(p_sample, 0.05).mean() == pytest.approx(0.01, rel=0.05)


def test_score_parquet_reads_in_batches(tmp_path):
    pytest.importorskip("pyarrow")
    df = pd.DataFrame({"x": np.arange(1000, dtype=float), "is_laundering": np.arange(1000) % 2})
    path = tmp_path / "t.parquet"
    df.to_parquet(path)
    out = mf.score_parquet(str(path), ["is_laundering"], {"double": (["x"], lambda b: 2 * b["x"])}, batch_size=128)
    assert len(out) == 1000 and out["score_double"].sum() == pytest.approx(2 * df["x"].sum())
    assert list(out.columns) == ["is_laundering", "score_double"]


def test_linear_matrix_log_transform():
    df = pd.DataFrame({"a": [0.0, np.e - 1, np.nan], "b": [-5.0, 1.0, 3.0]})
    m = mf.to_linear_matrix(df, ["a", "b"])
    assert m[1, 0] == pytest.approx(1.0) and np.isnan(m[2, 0]) and m[0, 1] == 0.0  # negatives clipped to 0
