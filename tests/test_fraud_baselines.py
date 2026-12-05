"""Tests for step 2 of project 2A: baselines, segments, metrics, text checks.

The leakage promise of step 2 is "learn on train, apply unchanged elsewhere". The tests check it directly: what the
rule scorer and the logistic pipeline learn must not move when validation or test rows change.
"""

import numpy as np
import pandas as pd
import pytest

from fincrime.common.metrics import precision_at_alert_rate, ranking_metrics, recall_at_alert_rate
from fincrime.fraud.baselines import RuleScorer, add_model_inputs, make_logistic, signed_log1p
from fincrime.fraud.data import text_anomalies
from fincrime.fraud.evaluation import customer_segment, pr_auc_interval


def make_clean(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Small fake 'clean table' with the columns the baselines use."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "TransactionID": np.arange(n),
            "isFraud": rng.binomial(1, 0.05, n),
            "TransactionAmt": np.round(rng.gamma(2, 50, n), 2),
            "hour": rng.integers(0, 24, n),
            "has_identity": rng.binomial(1, 0.25, n),
            "amt_has_sub_cent": rng.binomial(1, 0.1, n),
            "D1": np.where(rng.random(n) < 0.05, np.nan, rng.integers(0, 300, n)).astype(float),
            "p_email_provider": rng.choice(["gmail", "yahoo", "missing", "rare"], n, p=[0.5, 0.3, 0.19, 0.01]),
            "ProductCD": rng.choice(["W", "C", "H"], n),
            "card4": rng.choice(["visa", "mastercard", None], n),
            "card6": rng.choice(["debit", "credit"], n),
            "M4": rng.choice(["M0", "M2", None], n),
            "DeviceType": rng.choice(["desktop", "mobile", None], n),
            "os_family": rng.choice(["Windows", "iOS", "missing"], n),
            "browser_family": rng.choice(["chrome", "safari", "missing"], n),
            "uid": rng.choice([f"u{i}" for i in range(400)], n),
        }
    )
    for c in [f"C{i}" for i in range(1, 15)] + [f"D{i}" for i in range(1, 16)] + ["dist1", "dist2"]:
        if c != "D1":
            df[c] = np.where(rng.random(n) < 0.3, np.nan, rng.integers(-5, 50, n)).astype(float)
    for c in ["M1", "M2", "M3", "M5", "M6", "M7", "M8", "M9"]:
        df[c] = np.where(rng.random(n) < 0.4, np.nan, rng.integers(0, 2, n)).astype(float)
    return df


# --------------------------------------------------------------------------------------------- learn on train only
def test_rule_thresholds_depend_on_train_only():
    df = make_clean()
    train, test = df.iloc[:2000], df.iloc[2000:].copy()
    a = RuleScorer().fit(train)
    test["TransactionAmt"] *= 100  # wildly different test rows
    b = RuleScorer().fit(train)
    assert a.amount_threshold_ == b.amount_threshold_ and a.risky_providers_ == b.risky_providers_
    assert np.array_equal(a.score(test), b.score(test))


def test_rules_require_fit_and_ignore_rare_providers():
    df = make_clean()
    with pytest.raises(RuntimeError):
        RuleScorer().score(df)
    df.loc[df["p_email_provider"] == "rare", "isFraud"] = 1  # 100 % fraud, but only ~30 rows
    assert "rare" not in RuleScorer(provider_min_rows=1000).fit(df).risky_providers_


def test_logistic_preprocessing_learned_on_train_only():
    df = add_model_inputs(make_clean())
    train, test = df.iloc[:2000], df.iloc[2000:].copy()
    pipe = make_logistic(min_frequency=20).fit(train, train["isFraud"])
    medians = pipe.named_steps["prep"].named_transformers_["counts_deltas"].named_steps["impute"].statistics_
    expected = signed_log1p(train[["C1"]].to_numpy()).ravel()
    assert medians[0] == pytest.approx(np.nanmedian(expected))  # C1 median comes from train rows
    test["browser_family"] = "brand_new_browser"  # unseen category at scoring time must not crash
    assert pipe.predict_proba(test)[:, 1].shape == (len(test),)


def test_model_inputs_are_row_wise():
    df = make_clean()
    full = add_model_inputs(df)
    head = add_model_inputs(df.iloc[:100])
    pd.testing.assert_frame_equal(head, full.iloc[:100])
    assert full.loc[df["hour"] == 0, "hour_cos"].eq(1.0).all()  # hour 0 sits at angle 0 on the circle


# --------------------------------------------------------------------------------------------- segments
def test_customer_segments_use_train_labels_only():
    train = pd.DataFrame({"uid": ["a", "a", "b"], "isFraud": [0, 1, 0]})
    test = pd.DataFrame({"uid": ["a", "b", "c"], "isFraud": [1, 1, 1]})  # test labels must not matter
    assert customer_segment(test, train).tolist() == ["known_with_fraud", "known_no_fraud", "new"]


# --------------------------------------------------------------------------------------------- metrics
def test_alert_rate_metrics_by_hand():
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 1, 0] * 10)  # 20 frauds in 100 rows
    score = np.arange(100)[::-1].astype(float)  # first rows ranked highest
    # top 10 % = first 10 rows = 2 frauds
    assert recall_at_alert_rate(y, score, 0.10) == pytest.approx(2 / 20)
    assert precision_at_alert_rate(y, score, 0.10) == pytest.approx(2 / 10)
    m = ranking_metrics(y, np.random.default_rng(0).random(100), 0.10)
    assert m["base_rate"] == pytest.approx(0.2) and m["max_recall@10%"] == pytest.approx(0.5)


def test_bootstrap_interval_contains_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.1, 2000)
    score = y + rng.normal(0, 1, 2000)
    groups = rng.integers(0, 300, 2000)
    lo, hi = pr_auc_interval(y, score, groups, n_boot=100)
    from sklearn.metrics import average_precision_score

    assert lo < average_precision_score(y, score) < hi


# --------------------------------------------------------------------------------------------- text check
def test_text_anomalies_detects_spaces_and_case():
    df = pd.DataFrame({"a": ["visa", "Visa", "visa ", None], "b": ["x", "y", "z", "x"]})
    out = text_anomalies(df, ["a", "b"]).set_index("column")
    assert out.loc["a", "with_spaces"] == 1 and out.loc["a", "case_or_space_collisions"] == 1
    assert out.loc["b", "with_spaces"] == 0 and out.loc["b", "case_or_space_collisions"] == 0
