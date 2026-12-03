"""Tests of the temporal split (fincrime.common.split).

What we want to guarantee: blocks are ordered in time, never share a day, respect the buffer, and a row's block
depends only on its own day (not on row order or on the other rows present).
"""

import numpy as np
import pandas as pd
import pytest

from fincrime.common.split import SECONDS_PER_DAY, TemporalSplit, day_index

SPLIT = TemporalSplit(train=(1, 10), valid=(13, 20), test=(23, 30), min_gap_days=2)


def _days(first: int, last: int) -> pd.DataFrame:
    return pd.DataFrame({"day": np.arange(first, last + 1)})


def test_blocks_are_ordered_disjoint_and_respect_the_buffer():
    tr, va, te = SPLIT.split(_days(0, 35))
    assert tr.day.max() < va.day.min() and va.day.max() < te.day.min()
    assert va.day.min() - tr.day.max() - 1 >= SPLIT.min_gap_days
    assert te.day.min() - va.day.max() - 1 >= SPLIT.min_gap_days
    assert set(tr.index).isdisjoint(va.index) and set(va.index).isdisjoint(te.index)


def test_ranges_are_inclusive_and_buffer_days_are_unused():
    block = SPLIT.assign(_days(0, 35)["day"])
    by_day = dict(zip(range(0, 36), block, strict=True))
    assert by_day[1] == "train" and by_day[10] == "train"  # both ends included
    assert by_day[11] == "unused" and by_day[12] == "unused"  # buffer
    assert by_day[0] == "unused" and by_day[31] == "unused"  # outside every block


def test_assignment_does_not_depend_on_row_order():
    df = _days(0, 35)
    shuffled = df.sample(frac=1.0, random_state=0)
    pd.testing.assert_series_equal(SPLIT.assign(shuffled["day"]).sort_index(), SPLIT.assign(df["day"]))


@pytest.mark.parametrize(
    "train, valid, test",
    [((1, 10), (5, 20), (23, 30)), ((1, 10), (11, 20), (23, 30)), ((10, 1), (13, 20), (23, 30))],
    ids=["overlap", "buffer_too_small", "reversed_range"],
)
def test_incoherent_split_is_rejected(train, valid, test):
    with pytest.raises(ValueError):
        TemporalSplit(train=train, valid=valid, test=test, min_gap_days=2)


def test_day_index_is_absolute():
    # A transaction must get the same day whether it is processed with the whole history or alone in a batch.
    seconds = pd.Series([86_400, 150 * SECONDS_PER_DAY + 3_600])
    assert day_index(seconds).tolist() == [1, 150]
    assert day_index(seconds.iloc[[1]]).tolist() == [150]


def test_project_split_config_loads():
    s = TemporalSplit.from_yaml("configs/split.yaml")
    assert s.train[0] < s.valid[0] < s.test[0]
