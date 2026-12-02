import pandas as pd
import pytest

from fincrime.common.split import add_day, temporal_split


def test_split_is_ordered_and_disjoint():
    df = add_day(pd.DataFrame({"TransactionDT": [i * 86_400 for i in range(30)]}))
    tr, va, te = temporal_split(df, (0, 10), (12, 20), (22, 30))
    assert tr.day.max() < va.day.min() and va.day.max() < te.day.min()


def test_overlapping_blocks_rejected():
    df = add_day(pd.DataFrame({"TransactionDT": [0, 86_400]}))
    with pytest.raises(ValueError):
        temporal_split(df, (0, 10), (5, 20), (22, 30))
