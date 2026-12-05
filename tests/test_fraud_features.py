"""Tests for step 3 of project 2A: behavioural features from the past only.

1. The fast vectorised computation equals a slow, obviously-correct brute force (loops over rows).
2. Same-second payments are NOT counted as "earlier" (strictly earlier rule).
3. No look-ahead: features of the first k payments are identical whether or not later payments exist.
4. Labels are never used, and row order does not matter.
"""

import numpy as np
import pandas as pd
import pytest

from fincrime.fraud.features import behaviour_feature_names, build_behaviour_features, is_new_value, window_stats


def make_history(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.sort(rng.integers(0, 20 * 86_400, n))
    t[10] = t[9]  # force a same-second tie
    return pd.DataFrame(
        {
            "TransactionID": np.arange(n),
            "TransactionDT": t,
            "TransactionAmt": np.round(rng.gamma(2, 40, n), 2),
            "uid": rng.choice([f"u{i}" for i in range(25)], n),
            "card1": rng.choice([1000, 1001, 1002], n),
            "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", None], n),
            "DeviceInfo": rng.choice(["Windows", "iOS Device", None], n),
            "isFraud": rng.binomial(1, 0.05, n),
        }
    )


def brute_force(df: pd.DataFrame, key: str, window: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    count, total, prev = [], [], []
    for _, row in df.iterrows():
        same = df[(df[key] == row[key]) & (df["TransactionDT"] < row["TransactionDT"])]
        if window is not None:
            same = same[same["TransactionDT"] >= row["TransactionDT"] - window]
        count.append(len(same))
        total.append(same["TransactionAmt"].sum())
        earlier = df[(df[key] == row[key]) & (df["TransactionDT"] < row["TransactionDT"])]
        prev.append(earlier["TransactionDT"].max() if len(earlier) else np.nan)
    return np.array(count, float), np.array(total, float), np.array(prev, float)


@pytest.mark.parametrize("window", [None, 3_600, 86_400])
def test_vectorised_equals_brute_force(window):
    df = make_history(250)
    fast = window_stats(df["uid"], df["TransactionDT"].to_numpy(), df["TransactionAmt"].to_numpy(), window)
    slow = brute_force(df, "uid", window)
    for a, b in zip(fast, slow, strict=True):
        np.testing.assert_allclose(a, b, equal_nan=True)


def test_same_second_payments_are_not_earlier():
    df = pd.DataFrame({"uid": ["a", "a", "a"], "TransactionDT": [100, 100, 200], "TransactionAmt": [1.0, 2.0, 4.0]})
    count, total, prev = window_stats(df["uid"], df["TransactionDT"].to_numpy(), df["TransactionAmt"].to_numpy(), None)
    assert count.tolist() == [0, 0, 2] and total.tolist() == [0.0, 0.0, 3.0]
    assert np.isnan(prev[0]) and np.isnan(prev[1]) and prev[2] == 100


@pytest.mark.parametrize("k", [1, 120, 399])
def test_prefix_invariance_no_look_ahead(k):
    df = make_history()  # already sorted by time
    full = build_behaviour_features(df)
    head = build_behaviour_features(df.iloc[:k])
    pd.testing.assert_frame_equal(head, full.iloc[:k])


def test_labels_are_not_used_and_order_does_not_matter():
    df = make_history()
    base = build_behaviour_features(df)
    shuffled_labels = df.assign(isFraud=np.random.default_rng(1).permutation(df["isFraud"].to_numpy()))
    pd.testing.assert_frame_equal(build_behaviour_features(shuffled_labels), base)
    shuffled_rows = df.sample(frac=1.0, random_state=3)
    pd.testing.assert_frame_equal(build_behaviour_features(shuffled_rows).loc[df.index], base)


def test_novelty_flags():
    keys = pd.Series(["a", "a", "a", "b"])
    values = pd.Series(["gmail", "gmail", None, "gmail"])
    t = np.array([10, 20, 30, 40])
    out = is_new_value(keys, values, t)
    assert out[0] == 1 and out[1] == 0 and np.isnan(out[2]) and out[3] == 1  # "gmail" is new for customer b


def test_feature_names_match_columns():
    assert list(build_behaviour_features(make_history(50)).columns) == behaviour_feature_names()


def test_novelty_is_empty_without_history_and_geo_ratio():
    df = pd.DataFrame(
        {
            "TransactionDT": [10, 20, 30],
            "TransactionAmt": [10.0, 1000.0, 100.0],
            "uid": ["a", "a", "a"],
            "card1": [1, 1, 1],
            "P_emaildomain": ["gmail.com", "gmail.com", "yahoo.com"],
            "DeviceInfo": [None, None, None],
        }
    )
    f = build_behaviour_features(df)
    assert np.isnan(f["uid_new_email"].iloc[0])  # first payment: no history, so no novelty
    assert f["uid_new_email"].iloc[1] == 0 and f["uid_new_email"].iloc[2] == 1  # known customer changes e-mail
    # third payment: arithmetic mean of (10, 1000) = 505 -> ratio 0.198; geometric mean = 100 -> ratio 1.0
    assert f["uid_amt_ratio"].iloc[2] == pytest.approx(100 / 505, rel=1e-5)
    assert f["uid_amt_ratio_geo"].iloc[2] == pytest.approx(1.0, rel=1e-5)
