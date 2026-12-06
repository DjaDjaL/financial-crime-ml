"""Project 2B (anti-money laundering): read, check and join the three IBM HI-Small files.

The data (IBM "Transactions for Anti Money Laundering", Kaggle, Altman et al., NeurIPS 2023 Datasets & Benchmarks)
---------------------------------------------------------------------------------------------------------------
Synthetic, produced by an agent-based simulator (AMLworld) calibrated on real transactions. Three files:

- HI-Small_Trans.csv: one row per transaction. Columns (community, checked by our header test):
      Timestamp, From Bank, Account, To Bank, Account, Amount Received, Receiving Currency,
      Amount Paid, Payment Currency, Payment Format, Is Laundering
  Note the TWO columns called "Account" (sender, then receiver): pandas would rename the second "Account.1".
  We give our own explicit names instead (TX_COLS below).
- HI-Small_Patterns.txt: the laundering attempts injected by the simulator, as blocks
      BEGIN LAUNDERING ATTEMPT - <TYPE>[: <detail>]
      <transaction lines, same 11 fields as the CSV>
      END LAUNDERING ATTEMPT - <TYPE>
  (format: community descriptions; NOT confirmed before our first run, so the parser is tolerant and counts every
  line it does not understand instead of failing).
- HI-Small_accounts.csv: one row per account, with its bank and the ENTITY (person or company) that owns it.
  Its exact columns were not documented where we looked: the reader matches them by name and the script prints them.

Why the accounts file matters (our hypothesis, to be checked): it would give a TRUE customer identifier (entity),
which project 2A had to reconstruct (uid). Several accounts of one entity can then be grouped.

Key choices made here
---------------------
- An account is identified by BANK + ACCOUNT NUMBER, never by the account number alone: the same number could exist
  in two banks (to be measured, see the step-1 script). Keys are strings "bank|account".
- Bank identifiers are normalised ("010" and "10" are the same bank) because the transactions file stores banks as
  integers and the accounts file might pad them with zeros.
- Every column derived from the LABEL (is_laundering, attempt_id, pattern_type, pattern_detail) is listed in
  LABEL_COLS. Later steps must never use them as model inputs (a test will check the feature lists).
- Nothing is dropped silently: rows that break the data contract stop the script (ValueError) or are counted.
"""

from __future__ import annotations

import csv
import importlib.util
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------------------------ column names
# Raw header of HI-Small_Trans.csv, in order (the second "Account" is the receiver's account).
RAW_TX_HEADER = [
    "Timestamp", "From Bank", "Account", "To Bank", "Account", "Amount Received", "Receiving Currency",
    "Amount Paid", "Payment Currency", "Payment Format", "Is Laundering",
]  # fmt: skip
# Our names, same order. snake_case, explicit sender / receiver.
TX_COLS = [
    "timestamp", "from_bank", "from_account", "to_bank", "to_account", "amount_received", "receiving_currency",
    "amount_paid", "payment_currency", "payment_format", "is_laundering",
]  # fmt: skip
TIME_FORMAT = "%Y/%m/%d %H:%M"  # e.g. "2022/09/01 00:20" (minute precision: many transactions share a timestamp)
TARGET = "is_laundering"
LABEL_COLS = [TARGET, "attempt_id", "pattern_type", "pattern_detail"]  # never model inputs

# Accounts file: we look for these logical columns, matched on normalised names (lower case, no spaces/underscores).
ACCOUNT_COL_CANDIDATES = {
    "bank": ["bankid", "bank"],
    "account": ["accountnumber", "account", "accountid"],
    "entity_id": ["entityid", "entity"],
    "entity_name": ["entityname"],
    "bank_name": ["bankname"],
}


# ------------------------------------------------------------------------------------------------ small helpers
def csv_engine() -> str:
    """"pyarrow" (several times faster on 5 million rows) when installed, else pandas' default C parser."""
    return "pyarrow" if importlib.util.find_spec("pyarrow") else "c"


def raw_header(path: str | Path) -> list[str]:
    """First line of a CSV file, split into fields (csv module: handles quotes correctly)."""
    with open(path, encoding="utf-8", newline="") as f:
        return next(csv.reader(f))


def head_lines(path: str | Path, n: int = 3, width: int = 200) -> list[str]:
    """First n lines of a text file, truncated: printed in the report so that any format surprise is visible."""
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for _ in range(n):
            line = f.readline()
            if not line:
                break
            out.append(line.rstrip("\n")[:width])
    return out


def normalise_bank(bank: pd.Series) -> pd.Series:
    """Bank identifiers as strings without leading zeros when they are numeric ("010" -> "10"); others unchanged."""
    s = bank.astype("string").str.strip()
    numeric = s.str.fullmatch(r"\d+").fillna(False)
    s = s.where(~numeric, s.str.lstrip("0").replace("", "0"))
    return s


def account_key(bank: pd.Series, account: pd.Series) -> pd.Series:
    """Account identifier = normalised bank + "|" + account number (strings)."""
    return normalise_bank(bank) + "|" + account.astype("string").str.strip()


# ------------------------------------------------------------------------------------------------ transactions
def check_tx_header(header: list[str]) -> None:
    """Data contract, part 1: the file has exactly the 11 expected columns in the expected order."""
    if [h.strip() for h in header] != RAW_TX_HEADER:
        raise ValueError(f"Unexpected transactions header.\n expected: {RAW_TX_HEADER}\n found:    {header}")


def read_transactions(path: str | Path) -> pd.DataFrame:
    """Read HI-Small_Trans.csv with our column names and explicit types.

    Identifiers are read as strings (an account number like "8000EBD30" is not a number; a bank "10" must not become
    10.0 because of a missing value). Amounts are float64 (money: we keep full precision). The label is int8.
    The `pyarrow` engine (see csv_engine) reads the 5 million rows several times faster than the default C engine.
    """
    check_tx_header(raw_header(path))
    dtypes = {c: "string" for c in TX_COLS}
    dtypes.update({"amount_received": "float64", "amount_paid": "float64", TARGET: "int8"})
    df = pd.read_csv(path, header=0, names=TX_COLS, dtype=dtypes, engine=csv_engine())
    df["timestamp"] = pd.to_datetime(df["timestamp"], format=TIME_FORMAT)
    return df


def validate_transactions(df: pd.DataFrame) -> None:
    """Data contract, part 2: stop the pipeline if a basic property is violated (better than a silent wrong result)."""
    problems = []
    if df.empty:
        problems.append("no rows")
    missing = df[TX_COLS].isna().sum()
    if missing.any():
        problems.append(f"missing values: {missing[missing > 0].to_dict()}")
    if not df[TARGET].isin([0, 1]).all():
        problems.append("label is not binary")
    if (df[["amount_received", "amount_paid"]] < 0).any().any():
        problems.append("negative amounts")
    if problems:
        raise ValueError("Transactions data contract violated: " + "; ".join(problems))


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Columns that only re-express each row (no information from other rows, no label): safe for any later step.

    - from_key / to_key: account identifiers (bank + account number).
    - day: whole days since the first midnight of the data (0, 1, 2, ...), hour: hour of day.
    - self_transfer: sender account = receiver account (expected for the "Reinvestment" format, to be measured).
    - same_bank: sender and receiver in the same bank.
    - cross_currency: the payment and receiving currencies differ (an exchange happened).
    """
    out = df.copy()
    out["from_key"] = account_key(out["from_bank"], out["from_account"])
    out["to_key"] = account_key(out["to_bank"], out["to_account"])
    start = out["timestamp"].min().normalize()  # midnight of the first day
    out["day"] = ((out["timestamp"] - start) // pd.Timedelta(days=1)).astype("int16")
    out["hour"] = out["timestamp"].dt.hour.astype("int8")
    out["self_transfer"] = (out["from_key"] == out["to_key"]).astype("int8")
    out["same_bank"] = (normalise_bank(out["from_bank"]) == normalise_bank(out["to_bank"])).astype("int8")
    out["cross_currency"] = (out["payment_currency"] != out["receiving_currency"]).astype("int8")
    return out


# ------------------------------------------------------------------------------------------------ accounts
def _normalise_name(name: str) -> str:
    return re.sub(r"[\s_\-]", "", name.strip().lower())


def match_account_columns(header: list[str]) -> dict[str, str]:
    """Map logical names (bank, account, entity_id, ...) to the actual column names of the accounts file.

    Matching is on normalised names, most specific candidate first ("bankid" before "bank", so that "Bank Name" is
    not taken for the bank identifier). Returns only the columns found; the caller decides what is mandatory.
    """
    norm = {_normalise_name(h): h for h in header}
    found: dict[str, str] = {}
    used: set[str] = set()
    for logical, candidates in ACCOUNT_COL_CANDIDATES.items():
        for cand in candidates:
            if cand in norm and norm[cand] not in used:
                found[logical] = norm[cand]
                used.add(norm[cand])
                break
    return found


def read_accounts(path: str | Path) -> tuple[pd.DataFrame, dict[str, str]]:
    """Read the accounts file; return a table with standard columns (key, bank, account, entity_id, ...) + the mapping.

    Raises ValueError if the bank or account column cannot be identified (the join would be meaningless).
    """
    header = raw_header(path)
    mapping = match_account_columns(header)
    if "bank" not in mapping or "account" not in mapping:
        raise ValueError(f"Cannot identify bank / account columns in the accounts file. Header: {header}")
    raw = pd.read_csv(path, dtype="string", engine=csv_engine())
    acc = pd.DataFrame({logical: raw[col].str.strip() for logical, col in mapping.items()})
    acc["key"] = account_key(acc["bank"], acc["account"])
    return acc, mapping


def entity_type(entity_name: pd.Series) -> pd.Series:
    """Text before the first '#' or digit of an entity name (e.g. "Corporation #33520" -> "Corporation").

    Our hypothesis: the simulator names entities "<type> #<number>"; the step-1 report shows the resulting types,
    which tells us whether this holds.
    """
    return entity_name.astype("string").str.extract(r"^\s*([^#\d]*?)\s*(?:#|\d|$)", expand=False).str.strip()


def attach_entities(df: pd.DataFrame, acc: pd.DataFrame) -> pd.DataFrame:
    """Add from_entity / to_entity (and the entity type if names exist) by joining the accounts table on the key.

    The accounts table must have one row per key (checked: a duplicated key would duplicate transactions).
    Accounts absent from the accounts file get a missing entity (counted in the report, not dropped).
    """
    if acc["key"].duplicated().any():
        raise ValueError(f"{int(acc['key'].duplicated().sum())} duplicated account keys in the accounts file")
    cols = ["key", "entity_id"] + (["entity_name"] if "entity_name" in acc else [])
    lookup = acc[cols].copy()
    if "entity_name" in lookup:
        lookup["entity_type"] = entity_type(lookup["entity_name"])
        lookup = lookup.drop(columns="entity_name")
    out = df
    for side in ("from", "to"):
        renamed = lookup.rename(columns={c: f"{side}_{c}" for c in lookup.columns if c != "key"})
        out = out.merge(renamed, left_on=f"{side}_key", right_on="key", how="left", validate="many_to_one")
        out = out.drop(columns="key")
    out["same_entity"] = (out["from_entity_id"] == out["to_entity_id"]).astype("boolean").fillna(False).astype("int8")
    return out


# ------------------------------------------------------------------------------------------------ patterns
BEGIN = re.compile(r"^\s*BEGIN LAUNDERING ATTEMPT\s*-\s*(?P<what>.+?)\s*$", re.IGNORECASE)
END = re.compile(r"^\s*END LAUNDERING ATTEMPT", re.IGNORECASE)


def parse_patterns(path: str | Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Parse the patterns file into one row per transaction, with the attempt it belongs to.

    Returns (table, counts). The table has the 11 transaction columns (our names) + attempt_id, pattern_type
    ("FAN-OUT", "CYCLE", ...) and pattern_detail (text after ':' on the BEGIN line, e.g. "Max 3 hops").
    `counts` records what the parser met: attempts, transaction lines, and lines it did not understand
    (outside a block, wrong number of fields, unclosed block). A tolerant parser that COUNTS its failures is safer
    here than a strict one: the format is not officially documented.
    """
    rows: list[list[str]] = []
    meta: list[tuple[int, str, str]] = []
    counts = {"attempts": 0, "tx_lines": 0, "outside_block": 0, "bad_field_count": 0, "unclosed": 0, "blank": 0}
    attempt, ptype, detail = -1, "", ""
    inside = False
    with open(path, encoding="utf-8", newline="") as f:
        for line in f:
            if not line.strip():
                counts["blank"] += 1
                continue
            m = BEGIN.match(line)
            if m:
                if inside:
                    counts["unclosed"] += 1
                attempt += 1
                counts["attempts"] += 1
                what = m.group("what")
                ptype, _, detail = (p.strip() for p in what.partition(":"))
                inside = True
                continue
            if END.match(line):
                inside = False
                continue
            fields = next(csv.reader([line.strip()]))
            if not inside:
                counts["outside_block"] += 1
            elif len(fields) != len(TX_COLS):
                counts["bad_field_count"] += 1
            else:
                rows.append(fields)
                meta.append((attempt, ptype.upper(), detail))
                counts["tx_lines"] += 1
    if inside:
        counts["unclosed"] += 1
    pat = pd.DataFrame(rows, columns=TX_COLS)
    pat["attempt_id"] = np.array([m[0] for m in meta], dtype="int32")
    pat["pattern_type"] = pd.Series([m[1] for m in meta], dtype="string")
    pat["pattern_detail"] = pd.Series([m[2] for m in meta], dtype="string")
    if not pat.empty:
        pat["timestamp"] = pd.to_datetime(pat["timestamp"], format=TIME_FORMAT)
        for c in ("amount_received", "amount_paid"):
            pat[c] = pat[c].astype("float64")
        pat[TARGET] = pat[TARGET].astype("int8")
    return pat, counts


# Columns used to recognise a pattern transaction in the transactions file (all fields except the label).
MATCH_COLS = [c for c in TX_COLS if c != TARGET]


def match_patterns(df: pd.DataFrame, pat: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Attach attempt_id / pattern_type / pattern_detail to the transactions that appear in the patterns file.

    Matching is exact on the 10 non-label fields (same generator, same text -> same parsed values).
    If two pattern rows are identical on these fields (ambiguous), the first attempt is kept and the duplicates are
    counted. Unmatched transactions get attempt_id = -1 and an empty pattern type.
    """
    keyed = pat.copy()
    for side in ("from", "to"):
        keyed[f"{side}_bank"] = normalise_bank(keyed[f"{side}_bank"])
    ambiguous = int(keyed.duplicated(MATCH_COLS).sum())
    keyed = keyed.drop_duplicates(MATCH_COLS)[MATCH_COLS + ["attempt_id", "pattern_type", "pattern_detail"]]
    left = df.copy()
    norm_from, norm_to = normalise_bank(left["from_bank"]), normalise_bank(left["to_bank"])
    left["_fb"], left["_tb"] = norm_from, norm_to
    right = keyed.rename(columns={"from_bank": "_fb", "to_bank": "_tb"})
    on = [c if c not in ("from_bank", "to_bank") else {"from_bank": "_fb", "to_bank": "_tb"}[c] for c in MATCH_COLS]
    found = right.merge(left[on].drop_duplicates(), on=on, how="inner")  # pattern rows present in the transactions
    out = left.merge(right, on=on, how="left", validate="many_to_one").drop(columns=["_fb", "_tb"])
    out["attempt_id"] = out["attempt_id"].fillna(-1).astype("int32")
    counts = {
        "pattern_rows": len(pat),
        "ambiguous_pattern_rows": ambiguous,
        "transactions_matched": int((out["attempt_id"] >= 0).sum()),
        "pattern_rows_not_found": len(right) - len(found),
    }
    return out, counts


# ------------------------------------------------------------------------------------------------ exchange rates
def implied_rates(df: pd.DataFrame, min_count: int = 50) -> pd.DataFrame:
    """Exchange rate implied by each cross-currency transaction: amount_received / amount_paid, per currency pair.

    If the simulator uses fixed rates, the ratio is (almost) constant within a pair: then amounts can be converted
    to one currency exactly. The coefficient of variation (std / mean) tells us. Pairs with fewer than `min_count`
    transactions are left out (too few to judge).
    """
    x = df.loc[(df["cross_currency"] == 1) & (df["amount_paid"] > 0)]
    ratio = x["amount_received"] / x["amount_paid"]
    g = ratio.groupby([x["payment_currency"], x["receiving_currency"]], observed=True)
    out = pd.DataFrame({"n": g.size(), "median_rate": g.median(), "cv": g.std() / g.mean()})
    return out[out["n"] >= min_count].sort_values("n", ascending=False)


def build_clean_table(tx: pd.DataFrame, acc: pd.DataFrame | None, pat: pd.DataFrame | None) -> pd.DataFrame:
    """Whole step-1 pipeline: contract checks, derived columns, entities (if available), patterns (if available)."""
    validate_transactions(tx)
    df = add_derived_columns(tx)
    if acc is not None and "entity_id" in acc:
        df = attach_entities(df, acc)
    if pat is not None and not pat.empty:
        df, _ = match_patterns(df, pat)
    for c in ("payment_format", "payment_currency", "receiving_currency"):
        df[c] = df[c].astype("category")  # few distinct values: category saves memory and speeds up groupby
    return df


# ------------------------------------------------------------------------------------------------ amounts in USD
def usd_rates(df: pd.DataFrame, min_count: int = 20) -> pd.DataFrame:
    """Value of one unit of each currency in US dollars, from the cross-currency transactions themselves.

    Step 1 showed that the simulator uses (almost) fixed exchange rates. For a currency X we have two estimates:
    - direct:  median of amount_received / amount_paid over X -> US Dollar transactions (USD received per X paid);
    - inverse: 1 / median of amount_received / amount_paid over US Dollar -> X transactions.
    We keep the direct one when it has at least `min_count` transactions, else the inverse, and report both so that
    their agreement can be checked. US Dollar is 1 by definition. A currency with neither estimate is left missing
    (the caller must check: an amount we cannot convert must not silently become 0).
    """
    x = df.loc[(df["cross_currency"] == 1) & (df["amount_paid"] > 0)]
    ratio = x["amount_received"] / x["amount_paid"]
    pay, rec = x["payment_currency"].astype("string"), x["receiving_currency"].astype("string")
    to_usd = ratio[rec == "US Dollar"].groupby(pay[rec == "US Dollar"]).agg(["median", "size"])
    from_usd = ratio[pay == "US Dollar"].groupby(rec[pay == "US Dollar"]).agg(["median", "size"])
    currencies = sorted(set(df["payment_currency"].astype("string")) | set(df["receiving_currency"].astype("string")))
    rows = []
    for c in currencies:
        direct = to_usd.loc[c] if c in to_usd.index else None
        inverse = from_usd.loc[c] if c in from_usd.index else None
        d = float(direct["median"]) if direct is not None else np.nan
        i = 1.0 / float(inverse["median"]) if inverse is not None and inverse["median"] > 0 else np.nan
        nd = int(direct["size"]) if direct is not None else 0
        ni = int(inverse["size"]) if inverse is not None else 0
        if c == "US Dollar":
            rate, source = 1.0, "definition"
        elif nd >= min_count:
            rate, source = d, "direct"
        elif ni >= min_count:
            rate, source = i, "inverse"
        else:
            rate, source = np.nan, "none"
        rows.append({"currency": c, "usd_per_unit": rate, "source": source, "direct": d, "n_direct": nd,
                     "inverse": i, "n_inverse": ni})
    out = pd.DataFrame(rows).set_index("currency")
    out["direct_vs_inverse_gap"] = (out["direct"] / out["inverse"] - 1).abs()
    return out


def add_amount_usd(df: pd.DataFrame, rates: pd.DataFrame) -> pd.DataFrame:
    """amount_usd = amount_paid x value in USD of the payment currency. Raises if a currency has no rate."""
    per_unit = df["payment_currency"].astype("string").map(rates["usd_per_unit"])
    if per_unit.isna().any():
        missing = sorted(df.loc[per_unit.isna(), "payment_currency"].astype("string").unique())
        raise ValueError(f"No USD rate for: {missing}")
    out = df.copy()
    out["amount_usd"] = df["amount_paid"].to_numpy() * per_unit.to_numpy(dtype="float64")
    return out
