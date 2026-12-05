"""Frozen temporal split with buffer days between blocks.

What this module does
---------------------
1. Turns a time in seconds into an ABSOLUTE day index (day = seconds // 86400).
2. Holds the split definition (train / valid / test day ranges + minimum buffer), checks it is coherent,
   and assigns every row to "train", "valid", "test" or "unused" (buffer days, or days outside every block).

Why a temporal split and not a random one
-----------------------------------------
A model in production scores tomorrow's transactions with what it learned from yesterday's. A random split mixes
past and future: the model would learn from transactions of a card that happen AFTER the ones it is tested on, and
fraud patterns drift over time (in IEEE-CIS the fraud rate is 2.5 % in the first month, 3.4-4 % afterwards).
A random split would give optimistic numbers that the bank would never see.

Why ABSOLUTE days (and not "day minus the first day of the data")
-----------------------------------------------------------------
The skeleton version computed `day = (t - t.min()) // 86400`. That depends on WHICH rows are in the table: the same
transaction would get day 150 in the full file but day 0 if scored alone in a batch. Any feature built on the day
would then differ between training and serving ("train/serve skew"). The absolute index only depends on the row.
In IEEE-CIS, TransactionDT starts at 86 400 seconds, so the absolute index already runs from day 1 to day 182.

Convention
----------
Ranges are INCLUSIVE on both ends, as people say them ("train on days 1 to 120"). The buffer between two blocks
is the number of days strictly between them: train [1, 120] and valid [124, 150] leave days 121, 122, 123 -> 3 days.

Alternatives considered
-----------------------
- Expanding-window cross-validation (several train/valid cut-offs): better estimate of variance, but 3-5 times the
  training cost; possible later for the final model, not needed to build the pipeline.
- Splitting by customer (GroupKFold on uid): removes the "known customer" effect but breaks time order. We keep time
  order and report known vs new customers separately instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fincrime.common.config import load_yaml

SECONDS_PER_DAY = 86_400
BLOCKS = ("train", "valid", "test")
UNUSED = "unused"


def day_index(seconds: pd.Series) -> pd.Series:
    """Absolute day index of a time given in seconds. int16 is enough (max 32 767 days) and saves memory."""
    return (seconds // SECONDS_PER_DAY).astype("int16")


@dataclass(frozen=True)
class TemporalSplit:
    """Inclusive day ranges for train, valid and test, plus the minimum number of buffer days between blocks.

    `frozen=True` makes the object read-only: once the split is loaded, no code can modify it by accident.
    """

    train: tuple[int, int]
    valid: tuple[int, int]
    test: tuple[int, int]
    min_gap_days: int = 0

    def __post_init__(self) -> None:
        # Fail loudly at load time rather than producing a silently wrong split.
        for name in BLOCKS:
            first, last = getattr(self, name)
            if first > last:
                raise ValueError(f"{name}: first day {first} is after last day {last}.")
        for earlier, later in (("train", "valid"), ("valid", "test")):
            gap = getattr(self, later)[0] - getattr(self, earlier)[1] - 1  # days strictly between the two blocks
            if gap < 0:
                raise ValueError(f"{earlier} and {later} overlap or are not in time order.")
            if gap < self.min_gap_days:
                raise ValueError(f"Only {gap} buffer days between {earlier} and {later}; {self.min_gap_days} required.")

    @classmethod
    def from_yaml(cls, relative_path: str | Path = "configs/split.yaml") -> TemporalSplit:
        cfg = load_yaml(relative_path)
        return cls(
            train=tuple(cfg["train"]),
            valid=tuple(cfg["valid"]),
            test=tuple(cfg["test"]),
            min_gap_days=int(cfg.get("min_gap_days", 0)),
        )

    def assign(self, day: pd.Series) -> pd.Series:
        """Block name of every row ("train" / "valid" / "test" / "unused"), aligned on the input index.

        Only the row's own day is used, so the result does not depend on row order or on the other rows.
        """
        conditions = [day.between(*getattr(self, name)) for name in BLOCKS]  # between() is inclusive on both ends
        labels = np.select(conditions, list(BLOCKS), default=UNUSED)
        return pd.Series(labels, index=day.index, name="block")

    def split(self, df: pd.DataFrame, day_col: str = "day") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """(train, valid, test) row subsets. Buffer rows are dropped. Original row order is kept inside each block."""
        block = self.assign(df[day_col])
        train, valid, test = (df[block == name] for name in BLOCKS)
        return train, valid, test  # explicit 3-tuple: mypy checks the return type without a "type: ignore"
