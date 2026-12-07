"""Tests of src/fincrime/aml/data.py on tiny synthetic files written in a temporary folder (no real data needed)."""

from __future__ import annotations

import pandas as pd
import pytest

from fincrime.aml.data import (
    LABEL_COLS,
    TARGET,
    account_key,
    add_derived_columns,
    attach_entities,
    entity_type,
    implied_rates,
    match_account_columns,
    match_patterns,
    parse_patterns,
    read_accounts,
    read_transactions,
    validate_transactions,
)

HEADER = ("Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
          "Amount Paid,Payment Currency,Payment Format,Is Laundering")
ROWS = [
    "2022/09/01 00:20,10,8000EBD30,10,8000EBD30,3697.34,US Dollar,3697.34,US Dollar,Reinvestment,0",
    "2022/09/01 00:20,3208,8000F4580,1,8000F5340,0.01,US Dollar,0.01,US Dollar,Cheque,0",
    "2022/09/01 23:59,1,8000F5340,3208,8000F4580,90.00,Euro,100.00,US Dollar,Wire,1",
    "2022/09/02 01:05,10,8000EBD30,1,8000F5340,45.00,Euro,50.00,US Dollar,ACH,1",
]


def write(tmp_path, name, lines):
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_read_transactions_names_types_and_time(tmp_path):
    df = read_transactions(write(tmp_path, "t.csv", [HEADER, *ROWS]))
    assert list(df.columns[:5]) == ["timestamp", "from_bank", "from_account", "to_bank", "to_account"]
    assert df["from_account"].iloc[0] == "8000EBD30"  # identifiers stay strings
    assert df["amount_paid"].dtype == "float64" and df[TARGET].tolist() == [0, 0, 1, 1]
    assert df["timestamp"].iloc[2] == pd.Timestamp("2022-09-01 23:59")


def test_wrong_header_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unexpected transactions header"):
        read_transactions(write(tmp_path, "t.csv", [HEADER.replace("Is Laundering", "Label"), *ROWS]))


@pytest.mark.parametrize("bad", [{TARGET: 2}, {"amount_paid": -1.0}, {"from_account": None}])
def test_contract_rejects_bad_rows(tmp_path, bad):
    df = read_transactions(write(tmp_path, "t.csv", [HEADER, *ROWS]))
    col, value = next(iter(bad.items()))
    df.loc[0, col] = value
    with pytest.raises(ValueError, match="contract"):
        validate_transactions(df)


def test_account_key_normalises_banks_and_separates_same_number():
    k = account_key(pd.Series(["010", "10", "11"]), pd.Series(["A1", "A1", "A1"]))
    assert k[0] == k[1] == "10|A1"  # same bank written two ways -> same account
    assert k[2] != k[0]  # same number in another bank -> another account


def test_derived_columns(tmp_path):
    df = add_derived_columns(read_transactions(write(tmp_path, "t.csv", [HEADER, *ROWS])))
    assert df["day"].tolist() == [0, 0, 0, 1]  # 23:59 is still day 0; next day after midnight
    assert df["hour"].tolist() == [0, 0, 23, 1]
    assert df["self_transfer"].tolist() == [1, 0, 0, 0]
    assert df["cross_currency"].tolist() == [0, 0, 1, 1]
    assert not set(LABEL_COLS) & {"day", "hour", "self_transfer", "cross_currency", "from_key", "to_key"}


def test_accounts_mapping_prefers_bank_id_over_bank_name():
    m = match_account_columns(["Bank Name", "Bank ID", "Account Number", "Entity ID", "Entity Name"])
    assert m == {"bank": "Bank ID", "account": "Account Number", "entity_id": "Entity ID",
                 "entity_name": "Entity Name", "bank_name": "Bank Name"}


def test_entities_join_keeps_rows_and_flags_unknown_accounts(tmp_path):
    df = add_derived_columns(read_transactions(write(tmp_path, "t.csv", [HEADER, *ROWS])))
    acc_lines = ["Bank Name,Bank ID,Account Number,Entity ID,Entity Name",
                 "Bank A,010,8000EBD30,E1,Corporation #1",
                 "Bank B,3208,8000F4580,E2,Sole Proprietorship #22"]  # 1|8000F5340 deliberately absent
    acc, _ = read_accounts(write(tmp_path, "a.csv", acc_lines))
    out = attach_entities(df, acc)
    assert len(out) == len(df)  # a join must never duplicate or drop transactions
    assert out["from_entity_id"].tolist()[:2] == ["E1", "E2"]  # "010" matched bank 10
    assert out["from_entity_id"].isna().sum() == 1 and out["same_entity"].tolist()[0] == 1
    assert out["from_entity_type"].iloc[1] == "Sole Proprietorship"
    with pytest.raises(ValueError, match="duplicated"):
        attach_entities(df, pd.concat([acc, acc]))


def test_entity_type_parsing():
    assert entity_type(pd.Series(["Corporation #33520", "Partnership 12", "Individual"])).tolist() == [
        "Corporation", "Partnership", "Individual"]


def test_parse_patterns_blocks_details_and_counts(tmp_path):
    lines = [
        "BEGIN LAUNDERING ATTEMPT - FAN-OUT",
        ROWS[2], ROWS[3],
        "END LAUNDERING ATTEMPT - FAN-OUT",
        "",
        "BEGIN LAUNDERING ATTEMPT - CYCLE:  Max 3 hops",
        ROWS[2],
        "2022/09/01 00:20,only,three",  # wrong number of fields: counted, not parsed
        "END LAUNDERING ATTEMPT - CYCLE",
        ROWS[3],  # outside any block: counted
    ]
    pat, counts = parse_patterns(write(tmp_path, "p.txt", lines))
    assert counts["attempts"] == 2 and counts["tx_lines"] == 3
    assert counts["bad_field_count"] == 1 and counts["outside_block"] == 1 and counts["unclosed"] == 0
    assert pat["pattern_type"].tolist() == ["FAN-OUT", "FAN-OUT", "CYCLE"]
    assert pat["pattern_detail"].iloc[2] == "Max 3 hops" and pat["attempt_id"].tolist() == [0, 0, 1]


def test_match_patterns_exact_with_bank_padding(tmp_path):
    df = add_derived_columns(read_transactions(write(tmp_path, "t.csv", [HEADER, *ROWS])))
    padded = ROWS[3].replace("2022/09/02 01:05,10,", "2022/09/02 01:05,010,")  # same transaction, bank written "010"
    ghost = ROWS[3].replace("50.00,US Dollar", "51.00,US Dollar")  # not in the transactions file
    lines = ["BEGIN LAUNDERING ATTEMPT - STACK", ROWS[2], padded, ghost, "END LAUNDERING ATTEMPT - STACK"]
    pat, _ = parse_patterns(write(tmp_path, "p.txt", lines))
    out, counts = match_patterns(df, pat)
    assert len(out) == len(df)
    assert out["attempt_id"].tolist() == [-1, -1, 0, 0]
    assert counts["transactions_matched"] == 2 and counts["pattern_rows_not_found"] == 1


def test_implied_rates_are_constant_for_a_fixed_rate():
    df = pd.DataFrame({
        "cross_currency": [1] * 60, "payment_currency": ["US Dollar"] * 60, "receiving_currency": ["Euro"] * 60,
        "amount_paid": [10.0 * (i + 1) for i in range(60)], "amount_received": [9.0 * (i + 1) for i in range(60)],
    })
    r = implied_rates(df)
    assert r["median_rate"].iloc[0] == pytest.approx(0.9) and r["cv"].iloc[0] == pytest.approx(0.0, abs=1e-12)
