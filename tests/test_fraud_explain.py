"""Tests for step 7 of project 2A: SHAP values and groups of columns.

What must hold: every model column belongs to a named family; near-duplicate columns (including columns missing on
the same rows) end up in the same correlation cluster; group importance uses the SUM of the members' contributions;
LightGBM's TreeSHAP values add up to the raw score.
"""

import numpy as np
import pandas as pd
import pytest

from fincrime.fraud.explain import correlation_groups, family_of, group_importance
from fincrime.fraud.models import feature_sets


def test_every_model_column_has_a_family():
    assert all(family_of(c) != "other" for c in feature_sets()["A"])


def test_correlation_groups_join_near_duplicates_and_shared_missingness():
    rng = np.random.default_rng(0)
    n = 2_000
    a = rng.normal(size=n)
    block = rng.random(n) < 0.6  # rows where a whole block of columns is empty
    x = pd.DataFrame({
        "a": a, "a_copy": a + rng.normal(scale=0.01, size=n), "alone": rng.normal(size=n),
        "v1": np.where(block, np.nan, rng.normal(size=n)), "v2": np.where(block, np.nan, rng.normal(size=n)),
    })
    g = correlation_groups(x)
    assert g["a"] == g["a_copy"] and g["a"] != g["alone"]
    assert g["v1"] == g["v2"]  # same missing rows: the trees see them alike


def test_group_importance_sums_members_before_taking_absolute_values():
    shap = pd.DataFrame({"x1": [1.0, -1.0], "x2": [-1.0, 1.0], "z": [0.5, 0.5]})
    groups = pd.Series({"x1": "x", "x2": "x", "z": "z"})
    imp = group_importance(shap, groups)
    assert imp.loc["x", "mean_abs_shap"] == 0.0  # opposite pushes cancel inside the group
    assert imp.loc["z", "mean_abs_shap"] == 0.5 and imp.loc["x", "n_columns"] == 2


def test_lightgbm_treeshap_is_additive():
    pytest.importorskip("lightgbm")
    from fincrime.fraud.explain import shap_values
    from fincrime.fraud.models import train_lgbm

    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(800, 3)).astype("float32"), columns=["a", "b", "c"])
    y = (x["a"] * x["b"] + rng.normal(scale=0.5, size=800) > 0.8).astype(int).to_numpy()
    booster, _ = train_lgbm(x[:600], y[:600], x[600:], y[600:], params={"objective": "binary", "verbose": -1,
                                                                         "metric": "average_precision", "seed": 0})
    shap, base = shap_values(booster, x[600:])
    raw = booster.predict(x[600:], raw_score=True, num_iteration=booster.best_iteration)
    assert np.allclose(base + shap.sum(axis=1), raw, atol=1e-6)
