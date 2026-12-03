"""Leakage and correctness tests for step 1 of project 2A (fincrime.fraud.data).

The step-1 pipeline promises to be ROW-WISE: each output value depends only on its own row. Three generic tests
check that promise on a small synthetic table with the real column names, without needing the Kaggle files:
1. prefix invariance: processing the first k rows gives exactly the first k rows of processing the whole table
   -> adding FUTURE rows never changes the past (no look-ahead);
2. label invariance: shuffling isFraud changes no other column -> nothing is derived from the target;
3. order invariance: shuffling the rows gives the same values per transaction -> nothing depends on row position.
Then specific tests for the join and the uid.
"""

import numpy as np
import pandas as pd
import pytest

from fincrime.fraud.data import (
    ID_COL,
    TARGET,
    add_uid,
    build_clean_table,
    join_identity,
    transaction_dtypes,
    validate_transactions,
)


def make_raw(n: int = 300, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Small fake transaction + identity tables with the real column names and value formats."""
    rng = np.random.default_rng(seed)
    day = np.sort(rng.integers(1, 183, n))
    tx = pd.DataFrame(
        {
            ID_COL: np.arange(2_987_000, 2_987_000 + n),
            "TransactionDT": day * 86_400 + rng.integers(0, 86_400, n),
            TARGET: rng.binomial(1, 0.05, n),
            "TransactionAmt": np.where(rng.random(n) < 0.1, 57.948, np.round(rng.gamma(2, 50, n), 2)),
            "ProductCD": rng.choice(["W", "C", "H"], n),
            "card1": rng.integers(1000, 1010, n),
            "card6": rng.choice(["debit", "credit", "charge card", None], n),
            "addr1": np.where(rng.random(n) < 0.1, np.nan, rng.integers(100, 105, n)).astype(float),
            "P_emaildomain": rng.choice(["gmail.com", "gmail", "yahoo.fr", None], n),
            "R_emaildomain": rng.choice(["hotmail.com", None], n),
            "C1": rng.integers(0, 5, n).astype(float),
            "D1": np.where(rng.random(n) < 0.02, np.nan, rng.integers(0, 50, n)).astype(float),
            "M1": rng.choice(["T", "F", None], n),
            "M4": rng.choice(["M0", "M2", None], n),
            "M6": rng.choice(["T", "F", None], n),
            "V1": rng.random(n),
        }
    )
    with_id = rng.random(n) < 0.25
    idt = pd.DataFrame(
        {
            ID_COL: tx.loc[with_id, ID_COL].to_numpy(),
            "id_30": rng.choice(["Windows 10", "iOS 11.1.2", None], with_id.sum()),
            "id_31": rng.choice(["chrome 63.0", "mobile safari 11.0"], with_id.sum()),
            "DeviceType": rng.choice(["desktop", "mobile"], with_id.sum()),
            "DeviceInfo": rng.choice(["SM-G892A Build/NRD90M", "Windows", None], with_id.sum()),
        }
    )
    return tx, idt


def _identity_rows_of(idt: pd.DataFrame, tx: pd.DataFrame) -> pd.DataFrame:
    return idt[idt[ID_COL].isin(tx[ID_COL])]


# --------------------------------------------------------------------------------------------- generic leakage tests
@pytest.mark.parametrize("k", [1, 50, 299])
def test_prefix_invariance_no_look_ahead(k):
    tx, idt = make_raw()
    full = build_clean_table(tx, idt)
    head_tx = tx.iloc[:k]
    head = build_clean_table(head_tx, _identity_rows_of(idt, head_tx))
    pd.testing.assert_frame_equal(head, full.iloc[:k])


def test_label_invariance_nothing_derived_from_target():
    tx, idt = make_raw()
    shuffled = tx.copy()
    shuffled[TARGET] = np.random.default_rng(1).permutation(tx[TARGET].to_numpy())
    a = build_clean_table(tx, idt).drop(columns=TARGET)
    b = build_clean_table(shuffled, idt).drop(columns=TARGET)
    pd.testing.assert_frame_equal(a, b)


def test_order_invariance():
    tx, idt = make_raw()
    a = build_clean_table(tx, idt).set_index(ID_COL)
    b = build_clean_table(tx.sample(frac=1.0, random_state=2), idt).set_index(ID_COL).loc[a.index]
    pd.testing.assert_frame_equal(a, b)


# --------------------------------------------------------------------------------------------- join
def test_left_join_keeps_every_transaction_and_flags_identity():
    tx, idt = make_raw()
    out = join_identity(tx, idt)
    assert len(out) == len(tx)
    assert out["has_identity"].sum() == len(idt)
    assert out.loc[out["has_identity"] == 0, "DeviceType"].isna().all()


def test_join_rejects_duplicates_and_orphans():
    tx, idt = make_raw()
    with pytest.raises(ValueError):
        join_identity(tx, pd.concat([idt, idt.iloc[:1]]))  # duplicated TransactionID in identity
    orphan = idt.iloc[:1].copy()
    orphan[ID_COL] = -1
    with pytest.raises(ValueError):
        join_identity(tx, pd.concat([idt, orphan]))  # identity row without a transaction


def test_contract_rejects_bad_labels():
    tx, _ = make_raw()
    tx.loc[0, TARGET] = 2
    with pytest.raises(ValueError):
        validate_transactions(tx)


# --------------------------------------------------------------------------------------------- cleaning details
def test_cleaning_values():
    tx, idt = make_raw()
    out = build_clean_table(tx, idt)
    assert set(out["M1"].dropna().unique()) <= {0.0, 1.0}
    assert "charge card" not in set(out["card6"].dropna())
    assert out.loc[tx["TransactionAmt"] == 57.948, "amt_has_sub_cent"].eq(1).all()
    assert out.loc[tx["TransactionAmt"] == np.round(tx["TransactionAmt"], 2), "amt_has_sub_cent"].eq(0).all()
    assert set(out["p_email_provider"]) <= {"gmail", "yahoo", "missing"}
    assert set(out["device_brand"]) <= {"SM", "WINDOWS", "MISSING"}


def test_float32_families_but_amount_stays_float64():
    dt = transaction_dtypes(["V1", "C14", "D15", "dist2", "DeviceType", "TransactionAmt", "card1"])
    assert dt == {"V1": "float32", "C14": "float32", "D15": "float32", "dist2": "float32", "TransactionAmt": "float64"}


# --------------------------------------------------------------------------------------------- uid
def test_uid_is_stable_over_time_for_the_same_card():
    # Same card seen on days 10 and 40: D1 grew by 30, so D1n = day - D1 is the same and so is the uid.
    df = pd.DataFrame({"card1": [1234, 1234], "addr1": [315.0, 315.0], "day": [10, 40], "D1": [5.0, 35.0]})
    out = add_uid(df)
    assert out["uid"].tolist() == ["1234_315_5", "1234_315_5"]
    assert out["uid_partial"].tolist() == [0, 0]


def test_uid_with_missing_parts_is_built_and_flagged():
    df = pd.DataFrame({"card1": [1234, 1234], "addr1": [np.nan, 315.0], "day": [10, 10], "D1": [5.0, np.nan]})
    out = add_uid(df)
    assert out["uid"].tolist() == ["1234_NA_5", "1234_315_NA"]
    assert out["uid_partial"].tolist() == [1, 1]
