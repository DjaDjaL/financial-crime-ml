"""Frozen temporal split with gaps between blocks."""

from __future__ import annotations

import pandas as pd

SECONDS_PER_DAY = 86_400


def add_day(df: pd.DataFrame, time_col: str = "TransactionDT") -> pd.DataFrame:
    """Add an integer day index (TransactionDT is an offset in seconds, not a date)."""
    out = df.copy()
    out["day"] = (out[time_col] - out[time_col].min()) // SECONDS_PER_DAY
    return out


def temporal_split(
    df: pd.DataFrame,
    train: tuple[int, int],
    valid: tuple[int, int],
    test: tuple[int, int],
    day_col: str = "day",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split on [start, end) day ranges. Ranges must be ordered and disjoint (gaps allowed)."""
    if not (train[1] <= valid[0] and valid[1] <= test[0]):
        raise ValueError("Blocks must be ordered in time and not overlap.")

    def pick(r: tuple[int, int]) -> pd.DataFrame:
        return df[(df[day_col] >= r[0]) & (df[day_col] < r[1])]

    return pick(train), pick(valid), pick(test)
