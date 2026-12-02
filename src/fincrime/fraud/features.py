"""Behavioural features computed from the past only (current row excluded)."""

from __future__ import annotations

import pandas as pd


def past_velocity(df: pd.DataFrame, key: str, time_col: str, amount_col: str, window: str) -> pd.DataFrame:
    """Count and sum of previous transactions of `key` within `window` (e.g. "24h").

    `time_col` must be a datetime column. closed="left" excludes the current row.
    Ties at the same timestamp: decide and test explicitly (TODO).
    """
    d = df.sort_values([key, time_col])
    roll = (
        d.set_index(time_col).groupby(key)[amount_col].rolling(window, closed="left").agg(["count", "sum"]).fillna(0.0)
    )
    out = d[[key, time_col]].copy()
    out[f"n_{window}"] = roll["count"].to_numpy()
    out[f"sum_{window}"] = roll["sum"].to_numpy()
    return out.loc[df.index]


# TODO: deviation from self (amount / running mean), novelty flags, time features,
# frequency encoding, out-of-time target encoding.
