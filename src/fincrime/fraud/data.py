"""Project 2A, step 1: load, join and clean the IEEE-CIS card fraud data, and build the approximate customer id (uid).

The golden rule of this module: EVERY TRANSFORMATION IS ROW-WISE
------------------------------------------------------------------
Each output value of a row is computed from that row only: never from other rows, never from the label, never from
statistics of the whole file (mean, quantiles, list of categories...). Consequences:
- no information can travel from the future to the past at this stage (no leakage by construction);
- the same function can be used at serving time on a single transaction and gives the same answer;
- the tests in tests/test_fraud_data.py check it mechanically: cleaning the first k rows gives exactly the first k
  rows of cleaning the full table ("prefix invariance"), and shuffling the label changes nothing else.
What is deliberately NOT done here, because it would need statistics of other rows:
- filling missing values (the median would come from the whole file; LightGBM handles NaN natively, and the logistic
  regression will impute with TRAIN statistics in step 2);
- encoding categories as pandas "category" dtype (the list of categories would come from the whole file, including
  test; it is built from TRAIN only when modelling);
- scaling, log transforms, frequency or target encodings, behavioural features (steps 2-3, past-only).

Inputs (Kaggle "ieee-fraud-detection", training files only: the Kaggle test file has no public labels)
-------------------------------------------------------------------------------------------------------
- train_transaction.csv: 590 540 rows x 394 columns, one row per transaction, label `isFraud`.
- train_identity.csv: device / network information, only for about a quarter of the transactions.

Column families (Vesta did not publish their meaning; descriptions are from the competition page and the EDA)
- TransactionDT: seconds from a hidden reference date (not a timestamp). TransactionAmt: amount in USD.
- card1-card6: card attributes (card1 has 13 553 distinct values: a card "bucket", not a card number).
- addr1, addr2: billing region and country codes. dist1, dist2: distances. P_/R_emaildomain: purchaser / recipient.
- C1-C14: counts (e.g. how many addresses are linked to the card). D1-D15: time deltas in days (D1 ~ days since the
  card relationship started). M1-M9: match flags (name on card = address...). V1-V339: Vesta engineered features.
- id_01-id_38, DeviceType, DeviceInfo: identity table.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from fincrime.common.split import SECONDS_PER_DAY, day_index

ID_COL = "TransactionID"
TIME_COL = "TransactionDT"
TARGET = "isFraud"
AMOUNT_COL = "TransactionAmt"

# ---------------------------------------------------------------------------------------------------------------------
# Reading the files with compact types
# ---------------------------------------------------------------------------------------------------------------------
# The raw transaction file has 394 columns; with pandas' default float64 the table takes about 2 GB in memory.
# The numeric families V, C, D and dist only need float32 (7 significant digits; their values are counts, deltas in
# days or engineered scores, all far below the float32 precision limit), which halves the memory. We give the types
# AT READ TIME so that the 2 GB float64 version never exists, instead of reading then converting (peak memory x1.5).
# Exception: TransactionAmt stays float64, because step 1 inspects its decimals (cents) and float32 would create fake
# decimals (e.g. 49.99 becomes 49.9900016...).
# The regex is anchored (^...$) so that "D\d+" matches D1-D15 but not DeviceType / DeviceInfo.
_FLOAT32_COLUMNS = re.compile(r"^(V\d+|C\d+|D\d+|dist\d)$")


def transaction_dtypes(columns: Iterable[str]) -> dict[str, str]:
    """dtype to use for each transaction column (columns not listed are left to pandas' default)."""
    dtypes = {c: "float32" for c in columns if _FLOAT32_COLUMNS.match(c)}
    dtypes[AMOUNT_COL] = "float64"
    return dtypes


def read_transactions(path: str | Path) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0).columns  # reads only the first line, to know the column names
    return pd.read_csv(path, dtype=transaction_dtypes(header))


def read_identity(path: str | Path) -> pd.DataFrame:
    # The identity table is small (about a quarter of the transactions, ~40 columns):
    # read it with pandas' defaults, then shrink the float columns.
    idt = pd.read_csv(path)
    float_cols = idt.select_dtypes("float64").columns
    idt[float_cols] = idt[float_cols].astype("float32")
    return idt


# ---------------------------------------------------------------------------------------------------------------------
# Data contract: what we assume about the raw data, checked before using it
# ---------------------------------------------------------------------------------------------------------------------
# If one of these assumptions is false, everything downstream is wrong in a silent way (duplicated rows after a join,
# NaN labels counted as legitimate, negative amounts in costs...). We prefer to stop with a clear message.
# Note: we do NOT require the file to be sorted by time. It is sorted (EDA), but no code here relies on row order:
# whenever order matters (behavioural features, step 3) the code sorts explicitly.
REQUIRED_COLUMNS = [ID_COL, TIME_COL, TARGET, AMOUNT_COL, "card1", "addr1", "D1"]


def validate_transactions(tx: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in tx.columns]
    if missing:
        raise ValueError(f"Missing columns in the transaction table: {missing}")
    if not tx[ID_COL].is_unique:
        raise ValueError("TransactionID is not unique: a join on it would duplicate rows.")
    if tx[TARGET].isna().any() or not tx[TARGET].isin([0, 1]).all():
        raise ValueError("isFraud must be 0 or 1 with no missing value.")
    if tx[TIME_COL].isna().any() or (tx[TIME_COL] < 0).any():
        raise ValueError("TransactionDT must be present and non-negative.")
    if tx[AMOUNT_COL].isna().any() or (tx[AMOUNT_COL] <= 0).any():
        raise ValueError("TransactionAmt must be present and strictly positive.")
    if tx["card1"].isna().any():
        raise ValueError("card1 has missing values: the uid below assumes it never does (true in the EDA).")


# ---------------------------------------------------------------------------------------------------------------------
# Join with the identity table
# ---------------------------------------------------------------------------------------------------------------------
# LEFT join: we keep every transaction, with or without identity information. An inner join would keep only 24 % of
# the rows, and precisely the riskier ones (7.8 % fraud with identity vs 2.1 % without in the EDA): the model would be
# trained on a biased population.
# `has_identity` records whether the transaction had an identity row. It is a fact known at transaction time (the
# device data are collected during the payment), so it is a legitimate feature, and it lets us tell apart
# "no identity row at all" from "identity row present but this field empty".
# `validate="one_to_one"` makes pandas raise an error if TransactionID were duplicated on either side.


def join_identity(tx: pd.DataFrame, idt: pd.DataFrame) -> pd.DataFrame:
    if not idt[ID_COL].is_unique:
        raise ValueError("TransactionID is not unique in the identity table.")
    orphans = ~idt[ID_COL].isin(tx[ID_COL])
    if orphans.any():
        raise ValueError(f"{int(orphans.sum())} identity rows have no matching transaction.")
    shared = (set(tx.columns) & set(idt.columns)) - {ID_COL}
    if shared:
        raise ValueError(f"Columns present in both tables (would be renamed _x/_y): {sorted(shared)}")

    out = tx.merge(idt, on=ID_COL, how="left", validate="one_to_one")
    out["has_identity"] = out[ID_COL].isin(idt[ID_COL]).astype("int8")
    if len(out) != len(tx):  # cannot happen after the checks above; kept as a last safety net
        raise AssertionError("The join changed the number of rows.")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Row-wise cleaning
# ---------------------------------------------------------------------------------------------------------------------
# M flags: M1-M3 and M5-M9 contain "T" (true), "F" (false) or nothing. We turn them into 1.0 / 0.0 / NaN so that both
# the logistic regression and LightGBM can use them as numbers. Missing stays missing (it is informative: for many
# products the check is simply not performed). M4 holds codes "M0", "M1", "M2": it stays a text category.
TF_FLAG_COLUMNS = ["M1", "M2", "M3", "M5", "M6", "M7", "M8", "M9"]

# card6 (card type): "credit" and "debit" make almost all rows; "debit or credit" and "charge card" are very rare
# (the script prints the counts). Rare levels give unstable estimates, so they are merged into "other".
# This mapping was decided by looking at the data, but it is a FIXED dictionary applied row by row, not learned:
# it does not change with the rows present, so it is still leak-free.
CARD6_MAP = {"debit or credit": "other", "charge card": "other"}

# E-mail domains: "gmail.com" and "gmail" are the same provider, as are "yahoo.com", "yahoo.fr", "ymail.com"...
# Keeping the part before the first dot groups them by provider (fewer, better-populated levels); the raw columns are
# kept as well, so a later step can still use the full domain. Same idea for the device fields: operating system
# family from id_30 ("Windows 10" -> "Windows"), browser family from id_31 ("chrome 63.0" -> "chrome"), brand from
# DeviceInfo ("SM-G892A Build/NRD90M" -> "SM", Samsung's model prefix). Coarse on purpose: the exact versions have
# hundreds of rare levels and change over time (new browser versions appear in the test month).
MISSING_TOKEN = "missing"


def _first_token(s: pd.Series, sep: str) -> pd.Series:
    """Part of each string before `sep`; missing values become the explicit "missing" category."""
    return s.astype("string").str.split(sep, n=1).str[0].fillna(MISSING_TOKEN)


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise cleaning of the joined table. Returns a new table; the input is not modified."""
    out = df.copy()

    # --- Time. `day` drives the temporal split; `hour` is the hour of day modulo 24. The reference date and time
    # zone are unknown, so hour 0 is not necessarily midnight, but the 24-hour cycle is real (activity and fraud
    # rate vary with it), which is all a model needs.
    out["day"] = day_index(out[TIME_COL])
    out["hour"] = ((out[TIME_COL] % SECONDS_PER_DAY) // 3600).astype("int8")

    # --- Amount with more than 2 decimals (10.5 % of rows in the EDA, e.g. 57.948). A price in USD has at most
    # 2 decimals, so these amounts were most likely converted from another currency: a proxy for a foreign card or
    # merchant. Computed in float64 with a small tolerance, because 68.5 * 100 = 6850.000000000001 in binary floats.
    cents = out[AMOUNT_COL].astype("float64") * 100
    out["amt_has_sub_cent"] = (np.abs(cents - np.round(cents)) > 1e-6).astype("int8")

    # --- M flags T/F -> 1/0. Any other value means the file is not what we think: stop rather than guess.
    for col in TF_FLAG_COLUMNS:
        if col not in out.columns:
            continue
        unexpected = set(out[col].dropna().unique()) - {"T", "F"}
        if unexpected:
            raise ValueError(f"{col} has unexpected values {sorted(unexpected)}; expected only 'T' / 'F'.")
        out[col] = out[col].map({"T": 1.0, "F": 0.0}).astype("float32")

    # --- Coarse categories (raw columns are kept next to them).
    if "card6" in out.columns:
        out["card6"] = out["card6"].replace(CARD6_MAP)
    for raw, new in (("P_emaildomain", "p_email_provider"), ("R_emaildomain", "r_email_provider")):
        if raw in out.columns:
            out[new] = _first_token(out[raw], ".")
    if "id_30" in out.columns:
        out["os_family"] = _first_token(out["id_30"], " ")
    if "id_31" in out.columns:
        out["browser_family"] = _first_token(out["id_31"], " ")
    if "DeviceInfo" in out.columns:
        out["device_brand"] = _first_token(_first_token(out["DeviceInfo"], " "), "-").str.upper()

    return out


# ---------------------------------------------------------------------------------------------------------------------
# Approximate customer id (uid)
# ---------------------------------------------------------------------------------------------------------------------
# The data has no customer id. Without one we cannot compute behaviour ("is this amount unusual FOR THIS CUSTOMER?"),
# nor measure whether the model only recognises customers it has already seen.
# Reconstruction (used by the winning Kaggle team, Chris Deotte / NVIDIA):
#     uid = card1 + addr1 + D1n,  with  D1n = day - D1
# D1 looks like "days since the card relationship started": it grows by 1 every day for the same card. D1 itself
# therefore changes from one transaction to the next, but day - D1 (the START date of the relationship) is constant.
# Combining a card bucket (card1), a billing region (addr1) and a start date (D1n) gives a plausible "one card holder".
#
# Hypotheses and known limits, each measured in the step-1 report:
# - it is an approximation: two holders can share the three values (merged uid), and one holder can be split if
#   D1n moves by one day (day boundaries, rounding). We floor D1n to an integer for that reason.
# - addr1 is missing for a noticeable share of rows (measured in the report) and D1 for 0.2 % (EDA).
#   We still build a uid, with "NA" in place of the missing part, so no row is lost, but we flag it
#   (`uid_partial` = 1): such a uid can merge many unrelated holders ("card1 X, no address"),
#   and behaviour features computed on it will be noisier. The report gives the share.
# - test: if the uid is a real person, his e-mail provider should rarely change; the report measures it.
#
# The uid is a GROUPING KEY, never a model feature: as a feature, LightGBM would learn "this exact customer committed
# fraud before", which does not generalise to new customers (the prototype already showed PR-AUC 0.68 on known uids vs
# 0.34 on new ones). We use it for (a) behaviour features from the past, (b) known vs new reporting, (c) bootstrap by
# customer. D1n itself is kept as a feature: it means "age of the card relationship", which is meaningful.


def add_uid(df: pd.DataFrame) -> pd.DataFrame:
    """Add D1n, uid and uid_partial. Needs the `day` column from `clean_transactions`."""
    out = df.copy()
    d1n = np.floor(out["day"].astype("float64") - out["D1"].astype("float64"))  # NaN where D1 is missing
    out["D1n"] = d1n.astype("float32")

    # "Int64" (capital I) is pandas' integer type that accepts missing values: 315.0 -> "315" instead of "315.0",
    # and NaN -> <NA>, which we replace by the visible token "NA".
    def as_text(s: pd.Series) -> pd.Series:
        return s.astype("Int64").astype("string").fillna("NA")

    out["uid"] = as_text(out["card1"]) + "_" + as_text(out["addr1"]) + "_" + as_text(d1n)
    out["uid_partial"] = (out["addr1"].isna() | out["D1"].isna()).astype("int8")
    return out


def build_clean_table(tx: pd.DataFrame, idt: pd.DataFrame) -> pd.DataFrame:
    """Full step-1 pipeline: contract checks -> left join -> row-wise cleaning -> uid."""
    validate_transactions(tx)
    return add_uid(clean_transactions(join_identity(tx, idt)))


# ---------------------------------------------------------------------------------------------------------------------
# Data-quality check on text columns (added in step 2)
# ---------------------------------------------------------------------------------------------------------------------
# Step 1 harmonised the text columns we use most (M flags, card6, e-mail, device), but nothing checked the others for
# two classic defects: stray spaces ("visa " vs "visa") and case variants ("Visa" vs "visa"). Either would split one
# category into two. This function only REPORTS them; fixing would be a deliberate, explicit mapping.


def text_anomalies(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Per text column: distinct values, values with leading/trailing spaces, values that collide once lower-cased
    and stripped (e.g. "Visa" and "visa "), and a few examples."""
    rows = []
    for col in columns:
        values = pd.Series(df[col].dropna().astype("object").unique(), dtype="object").astype(str)
        spaced = values[values != values.str.strip()]
        norm = values.str.strip().str.lower()
        collisions = norm[norm.duplicated(keep=False)]
        rows.append(
            {
                "column": col,
                "distinct": len(values),
                "with_spaces": len(spaced),
                "case_or_space_collisions": collisions.nunique(),
                "examples": ", ".join(sorted(values[norm.isin(collisions)].head(4))) or "-",
            }
        )
    return pd.DataFrame(rows)
