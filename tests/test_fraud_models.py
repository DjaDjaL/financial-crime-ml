"""Tests for step 4 of project 2A: what LightGBM receives.

The model itself is a library; what we must guarantee is the INPUT: categories learned on train only and identical
across blocks, unseen values handled, and no forbidden column (label, keys, raw time) in any feature set.
"""

import numpy as np
import pandas as pd
import pytest

from fincrime.fraud.models import IDENTIFIERS, feature_sets, learn_categories, model_frame


def test_categories_learned_on_train_and_unseen_values_become_missing():
    train = pd.DataFrame({"card4": ["visa", "mastercard", None], "C1": [1.0, 2.0, 3.0]})
    test = pd.DataFrame({"card4": ["visa", "brand_new_network", None], "C1": ["4", None, 6]})
    dtypes = learn_categories(train, ["card4"])
    a, b = model_frame(train, ["card4", "C1"], dtypes), model_frame(test, ["card4", "C1"], dtypes)
    assert list(a["card4"].cat.categories) == list(b["card4"].cat.categories)  # same list in every block
    assert pd.isna(b["card4"].iloc[1])  # value never seen in train -> missing, not a crash
    assert b["card4"].iloc[2] == "missing"  # missing is a category of its own
    assert b["C1"].dtype == np.float32 and b["C1"].iloc[0] == 4.0 and np.isnan(b["C1"].iloc[1])


def test_feature_sets_never_contain_label_keys_or_raw_time():
    sets = feature_sets()
    forbidden = {"isFraud", "TransactionID", "TransactionDT", "uid", "day", "P_emaildomain", "DeviceInfo"}
    for name, cols in sets.items():
        assert not forbidden & set(cols), name
        assert len(cols) == len(set(cols)), name  # no duplicates
    assert not set(IDENTIFIERS) & set(sets["A"]) and not set(IDENTIFIERS) & set(sets["B"])
    assert set(IDENTIFIERS) <= set(sets["C"])
    assert set(sets["A"]) < set(sets["B"]) < set(sets["C"])


def test_lightgbm_smoke():
    lgb = pytest.importorskip("lightgbm")  # skipped where LightGBM is not installed
    from fincrime.fraud.models import predict, train_lgbm

    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=600).astype("float32"), "b": rng.normal(size=600).astype("float32")})
    y = (x["a"] + rng.normal(scale=0.5, size=600) > 1.2).astype(int).to_numpy()
    booster, _ = train_lgbm(x[:400], y[:400], x[400:], y[400:], params={"objective": "binary", "verbose": -1,
                                                                         "metric": "average_precision", "seed": 0})
    assert isinstance(booster, lgb.Booster) and predict(booster, x[400:]).shape == (200,)
