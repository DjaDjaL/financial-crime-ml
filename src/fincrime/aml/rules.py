"""Project 2B, step 2: transparent typology rules, the first reference model (like the rules of project 2A, step 2).

What a typology rule is
-----------------------
Banks have long monitored transactions with rules written from known laundering typologies (FATF reports):
"an account that suddenly pays many new counterparties", "money that comes in and goes out again within two days".
Each rule raises an alert; analysts review the alerts. Rules are easy to explain to a regulator but produce many
false positives. Any model must beat them to be worth its complexity.

The five rules (features computed from the PAST only, thresholds from configs/rules.yaml)
------------------------------------------------------------------------------------------
For a transaction from account A to account B at time t (windows are [t - w, t), the current transaction is added
explicitly when it belongs to the quantity, and transactions at the same minute are never counted as "past"):
1. fan_out      : number of NEW receivers of A in the last 24 h (counterparties A had never paid before), current one
                  included. Many new receivers in a short time = fan-out / smurfing.
2. fan_in       : number of NEW senders of B in the last 24 h, current one included. Mirror image (collection
                  accounts, mules).
3. pass_through : A received money in the last 48 h, and what A has sent in the last 48 h (current included) is within
                  +/- 10 % of what it received. "Money in, money out" is the signature of an intermediary.
4. structuring  : the amount is just below a reporting threshold (USD 9,000 to 10,000; the USD 10,000 currency
                  transaction report threshold of the US Bank Secrecy Act is the classic reference), and A made at
                  least 3 such transactions in the last 72 h, current included.
5. reciprocal   : B already sent money to A in the last 7 days. Money going back and forth is the shortest cycle.
                  (Longer cycles need a graph search: step 4.)
Self-transfers (A = B, mostly "Reinvestment") are not counterparties: they are ignored as events and never fire.

How thresholds are set (no label, no validation or test data)
-------------------------------------------------------------
Windows, the structuring band and the pass-through tolerance are a priori choices written in the config.
The count thresholds of fan_out and fan_in are LEARNED ON TRAIN ONLY: the `quantile` (0.999) of the feature over the
training rows, but at least `min_threshold`. Learning a quantile uses no label, so it cannot overfit the labels, and
it adapts the rule to the activity level of this simulated world (a fixed "10 new receivers" means nothing without
knowing how active accounts are). Same principle as the amount threshold of the 2A rules (95th percentile of train).

Score
-----
score = number of rules fired (0 to 5) + a tie-break in [0, 1) that grows with the amount in USD. Transactions with
the same number of rules are ranked by amount (larger first): an analyst would look at the larger ones first.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fincrime.common.windows import window_events_at

RULES = ("fan_out", "fan_in", "pass_through", "structuring", "reciprocal")
HOUR = 3_600


@dataclass(frozen=True)
class RuleConfig:
    """Everything the rules need, read from configs/rules.yaml (see the module docstring)."""

    quantile: float
    fan_out_hours: int
    fan_out_min: int
    fan_in_hours: int
    fan_in_min: int
    pass_hours: int
    pass_tolerance: float
    struct_threshold_usd: float
    struct_margin: float
    struct_hours: int
    struct_min_count: int
    reciprocal_hours: int

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> RuleConfig:
        return cls(
            quantile=float(cfg["quantile"]),
            fan_out_hours=int(cfg["fan_out"]["window_hours"]),
            fan_out_min=int(cfg["fan_out"]["min_threshold"]),
            fan_in_hours=int(cfg["fan_in"]["window_hours"]),
            fan_in_min=int(cfg["fan_in"]["min_threshold"]),
            pass_hours=int(cfg["pass_through"]["window_hours"]),
            pass_tolerance=float(cfg["pass_through"]["amount_tolerance"]),
            struct_threshold_usd=float(cfg["structuring"]["threshold_usd"]),
            struct_margin=float(cfg["structuring"]["margin"]),
            struct_hours=int(cfg["structuring"]["window_hours"]),
            struct_min_count=int(cfg["structuring"]["min_count"]),
            reciprocal_hours=int(cfg["reciprocal"]["window_hours"]),
        )


def seconds(ts: pd.Series) -> np.ndarray:
    """Timestamps as integer seconds since 1970 (what the window functions expect)."""
    return ((ts - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)).to_numpy(dtype=np.int64)


def account_codes(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, int]:
    """Sender and receiver codes on ONE shared numbering of accounts (an account has the same code in both roles)."""
    codes, uniques = pd.factorize(pd.concat([df["from_key"], df["to_key"]], ignore_index=True))
    n = len(df)
    return codes[:n].astype(np.int64), codes[n:].astype(np.int64), len(uniques)


def rule_features(df: pd.DataFrame, cfg: RuleConfig) -> pd.DataFrame:
    """Past-only quantities behind the five rules, aligned with `df` (needs timestamp, from_key, to_key, amount_usd,
    self_transfer). Uses all rows as history: a test transaction may look at training-period transactions, as in
    production (the transactions are known; only their labels are not). No label is used anywhere."""
    t = seconds(df["timestamp"])
    a, b, n_acc = account_codes(df)
    real = (df["self_transfer"].to_numpy() == 0).astype(np.float64)  # self-transfers are not counterparties
    amount = df["amount_usd"].to_numpy(dtype=np.float64)

    pair = a * n_acc + b  # one integer per ordered (sender, receiver) pair
    first_t = pd.Series(t).groupby(pair).transform("min").to_numpy()
    new_pair = (t == first_t).astype(np.float64) * real  # first time A pays B (ties at the first minute all count)

    out = pd.DataFrame(index=df.index)
    out["counterparty"] = real  # 0 for a self-transfer: rule_flags never fires on those rows
    out["new_pair"] = new_pair
    out["out_new_receivers"] = _sum_events(a, t, a, t, new_pair, cfg.fan_out_hours * HOUR) + new_pair
    out["in_new_senders"] = _sum_events(b, t, b, t, new_pair, cfg.fan_in_hours * HOUR) + new_pair
    out["received_usd"] = _sum_events(a, t, b, t, amount * real, cfg.pass_hours * HOUR)  # what A received recently
    out["sent_usd"] = _sum_events(a, t, a, t, amount * real, cfg.pass_hours * HOUR) + amount * real
    low = cfg.struct_threshold_usd * (1 - cfg.struct_margin)
    band = ((amount >= low) & (amount < cfg.struct_threshold_usd)).astype(np.float64) * real
    out["struct_band"] = band
    out["struct_count"] = _sum_events(a, t, a, t, band, cfg.struct_hours * HOUR) + band
    reverse = b * n_acc + a  # the pair B -> A
    # events = real transactions keyed by their own pair; value 1 each, so the sum is the number of B -> A payments
    out["reciprocal_count"] = _sum_events(reverse, t, pair, t, real, cfg.reciprocal_hours * HOUR) * real
    return out


def _sum_events(
    q_codes: np.ndarray, q_t: np.ndarray, e_codes: np.ndarray, e_t: np.ndarray, values: np.ndarray, w: int
) -> np.ndarray:
    """Sum of event values in [t - w, t) for each query (thin wrapper, see fincrime.common.windows)."""
    return window_events_at(q_codes, q_t, e_codes, e_t, values, w)[1]


def learn_thresholds(train_features: pd.DataFrame, cfg: RuleConfig) -> dict[str, float]:
    """Count thresholds of fan_out and fan_in: train quantile, at least the configured minimum. No label used."""
    q = cfg.quantile
    return {
        "fan_out": max(float(cfg.fan_out_min), float(np.ceil(train_features["out_new_receivers"].quantile(q)))),
        "fan_in": max(float(cfg.fan_in_min), float(np.ceil(train_features["in_new_senders"].quantile(q)))),
    }


def rule_flags(features: pd.DataFrame, thresholds: dict[str, float], cfg: RuleConfig) -> pd.DataFrame:
    """0/1 flag of each rule for each transaction."""
    f = features
    received = f["received_usd"].to_numpy()
    ratio = np.divide(f["sent_usd"].to_numpy(), received, out=np.full(len(f), np.nan), where=received > 0)
    flags = pd.DataFrame(index=f.index)
    flags["fan_out"] = (f["out_new_receivers"] >= thresholds["fan_out"]).astype("int8")
    flags["fan_in"] = (f["in_new_senders"] >= thresholds["fan_in"]).astype("int8")
    flags["pass_through"] = (np.abs(ratio - 1) <= cfg.pass_tolerance).astype("int8")  # NaN (nothing received) -> 0
    flags["structuring"] = ((f["struct_band"] > 0) & (f["struct_count"] >= cfg.struct_min_count)).astype("int8")
    flags["reciprocal"] = (f["reciprocal_count"] >= 1).astype("int8")
    # A self-transfer is not a counterparty relation: no rule may fire on it (a test caught pass_through firing on
    # one, because the account's own recent sends and receipts happened to be within 10 %).
    return flags.mul(f["counterparty"].to_numpy().astype("int8"), axis=0).astype("int8")


def rule_score(flags: pd.DataFrame, amount_usd: pd.Series | np.ndarray) -> np.ndarray:
    """Number of rules fired + tie-break in [0, 1) growing with the amount (rank / (n + 1))."""
    amount = np.asarray(amount_usd, dtype=np.float64)
    tie = pd.Series(amount).rank(method="average").to_numpy() / (len(amount) + 1)
    return flags[list(RULES)].sum(axis=1).to_numpy(dtype=np.float64) + tie
