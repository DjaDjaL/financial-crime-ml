"""Tests of project 2B step 2: past-only windows, USD conversion, typology rules, F1 helpers and the frozen split."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fincrime.aml.data import add_amount_usd, usd_rates
from fincrime.aml.rules import RuleConfig, learn_thresholds, rule_features, rule_flags, rule_score
from fincrime.common.config import load_yaml
from fincrime.common.metrics import best_rate_by_f1, f1_at_alert_rate
from fincrime.common.split import TemporalSplit
from fincrime.common.windows import window_events_at

CFG = RuleConfig.from_dict(load_yaml("configs/rules.yaml"))
T0 = pd.Timestamp("2022-09-01")


def tx(rows):
    """rows: (minutes after T0, sender, receiver, amount_usd). Builds the columns the rules need."""
    df = pd.DataFrame(rows, columns=["minute", "from_key", "to_key", "amount_usd"])
    df["timestamp"] = T0 + pd.to_timedelta(df["minute"], unit="min")
    df["self_transfer"] = (df["from_key"] == df["to_key"]).astype("int8")
    return df.drop(columns="minute")


# ------------------------------------------------------------------------------------------------ windows
def test_window_events_at_matches_brute_force():
    rng = np.random.default_rng(0)
    e_codes, e_t, vals = rng.integers(0, 5, 300), rng.integers(0, 1_000, 300), rng.random(300)
    q_codes, q_t = rng.integers(0, 5, 100), rng.integers(0, 1_000, 100)
    count, total = window_events_at(q_codes, q_t, e_codes, e_t, vals, 50)
    for i in range(100):
        m = (e_codes == q_codes[i]) & (e_t >= q_t[i] - 50) & (e_t < q_t[i])  # window [t - w, t)
        assert count[i] == m.sum() and total[i] == pytest.approx(vals[m].sum())


def test_window_excludes_same_time_and_includes_left_edge():
    count, _ = window_events_at(np.array([0]), np.array([100]), np.array([0, 0, 0]), np.array([50, 99, 100]),
                                np.ones(3), 50)
    assert count[0] == 2  # t=50 (left edge, included) and t=99; t=100 (same time) excluded


# ------------------------------------------------------------------------------------------------ USD
def test_usd_rates_direct_inverse_and_missing_currency():
    n = 30
    df = pd.DataFrame({
        "cross_currency": [1] * (2 * n),
        "payment_currency": ["Euro"] * n + ["US Dollar"] * n,
        "receiving_currency": ["US Dollar"] * n + ["Yen"] * n,
        "amount_paid": [100.0] * (2 * n), "amount_received": [117.0] * n + [10_540.0] * n,
    })
    r = usd_rates(df)
    assert r.loc["Euro", "usd_per_unit"] == pytest.approx(1.17) and r.loc["Euro", "source"] == "direct"
    assert r.loc["Yen", "usd_per_unit"] == pytest.approx(1 / 105.4) and r.loc["Yen", "source"] == "inverse"
    out = add_amount_usd(df, r)
    assert out["amount_usd"].iloc[0] == pytest.approx(117.0)
    with pytest.raises(ValueError, match="No USD rate"):
        add_amount_usd(df.assign(payment_currency="Ruble"), r)


# ------------------------------------------------------------------------------------------------ rules
def test_fan_out_counts_new_receivers_only():
    df = tx([(0, "A", "B1", 10), (10, "A", "B1", 10), (20, "A", "B2", 10), (30, "A", "B3", 10)])
    f = rule_features(df, CFG)
    assert f["out_new_receivers"].tolist() == [1, 1, 2, 3]  # B1 again at minute 10 is not new


def test_pass_through_and_reciprocal_and_self_transfer():
    df = tx([(0, "X", "A", 1_000), (60, "A", "B", 950), (120, "B", "A", 5), (180, "A", "A", 999)])
    f = rule_features(df, CFG)
    flags = rule_flags(f, {"fan_out": 99, "fan_in": 99}, CFG)
    assert f["received_usd"].iloc[1] == 1_000 and flags["pass_through"].iloc[1] == 1  # 950 / 1000 within 10 %
    assert flags["reciprocal"].tolist() == [0, 0, 1, 0]  # B -> A after A -> B
    assert flags.iloc[3].sum() == 0  # a self-transfer never fires


def test_structuring_needs_three_payments_in_band():
    df = tx([(0, "A", "B", 9_500), (60, "A", "C", 9_200), (120, "A", "D", 9_900), (180, "A", "E", 12_000)])
    flags = rule_flags(rule_features(df, CFG), {"fan_out": 99, "fan_in": 99}, CFG)
    assert flags["structuring"].tolist() == [0, 0, 1, 0]


def test_rule_features_use_the_past_only():
    rng = np.random.default_rng(1)
    n = 400
    df = tx([(int(m), f"a{rng.integers(0, 15)}", f"a{rng.integers(0, 15)}", float(rng.integers(1, 20_000)))
             for m in np.sort(rng.integers(0, 5_000, n))])
    full = rule_features(df, CFG)
    for k in (50, 200):
        head = rule_features(df.iloc[:k], CFG)
        pd.testing.assert_frame_equal(head, full.iloc[:k])  # adding later transactions never changes earlier ones


def test_thresholds_floor_and_score_order():
    f = pd.DataFrame({"out_new_receivers": [1.0] * 1_000, "in_new_senders": [1.0] * 999 + [8.0]})
    th = learn_thresholds(f, CFG)
    assert th["fan_out"] == CFG.fan_out_min and th["fan_in"] >= CFG.fan_in_min
    flags = pd.DataFrame({r: [0, 1, 1] for r in ("fan_out", "fan_in", "pass_through", "structuring", "reciprocal")})
    flags.loc[2, "fan_in"] = 0
    s = rule_score(flags, np.array([1e6, 1.0, 2.0]))
    assert s[1] > s[2] > s[0]  # more rules first, whatever the amount


# ------------------------------------------------------------------------------------------------ metrics, split
def test_f1_at_alert_rate_and_choice():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    s = np.arange(10, 0, -1).astype(float)  # perfect ranking
    assert f1_at_alert_rate(y, s, 0.2) == pytest.approx(1.0)
    assert f1_at_alert_rate(y, s, 0.4) == pytest.approx(2 * 0.5 * 1 / 1.5)
    assert best_rate_by_f1(y, s, (0.1, 0.2, 0.4))[0] == 0.2


def test_frozen_aml_split_leaves_the_tail_unused():
    split = TemporalSplit.from_yaml("configs/split_aml.yaml")
    blocks = split.assign(pd.Series(range(18))).tolist()
    assert blocks[:6] == ["train"] * 6 and blocks[6:8] == ["valid"] * 2 and blocks[8:10] == ["test"] * 2
    assert set(blocks[10:]) == {"unused"}
