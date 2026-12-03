"""Project 2A, step 1: build the clean IEEE-CIS table and check it before any modelling.

Run from the repository root:
    uv run python scripts/p2a_01_prepare_data.py
Reads:   data/raw/ieee/train_transaction.csv, data/raw/ieee/train_identity.csv   (paths in configs/paths.yaml)
Writes:  data/interim/ieee_clean.parquet   (clean table, read by all later 2A steps; never versioned in Git)
         reports/p2a_01_prepare_data.txt   (everything printed below)

The logic lives in src/fincrime/fraud/data.py (tested). This script only orchestrates it and MEASURES what we assume:
each section below prints the numbers that confirm or contradict one hypothesis of the step. Nothing here changes the
data based on what it measures; if a number is surprising, we decide what to do in the code, explicitly.

Why Parquet for the output: it keeps the column types (float32, int8, strings) that a CSV would lose, it is
compressed (the file is several times smaller than the CSVs), and later steps read only the columns they need in a
fraction of the time of the CSV. Needs the `pyarrow` package (already in pyproject.toml).
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import pandas as pd

from fincrime.common.config import load_yaml, repo_path
from fincrime.common.report import TextReport
from fincrime.common.split import UNUSED, TemporalSplit
from fincrime.fraud.data import (
    AMOUNT_COL,
    ID_COL,
    TARGET,
    TIME_COL,
    build_clean_table,
    read_identity,
    read_transactions,
)

OUTPUT = "data/interim/ieee_clean.parquet"


def sha256(path: Path) -> str:
    """Fingerprint of a raw file, for docs/data_card.md: proves later which exact file produced the results."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):  # read 1 MB at a time to keep memory flat
            h.update(chunk)
    return h.hexdigest()


def pct(x: float) -> str:
    return f"{100 * x:.2f} %"


def main() -> None:
    rep = TextReport("p2a_01_prepare_data")
    t0 = time.time()
    paths = load_yaml("configs/paths.yaml")["ieee"]
    tx_path, id_path = repo_path(paths["transactions"]), repo_path(paths["identity"])

    # ------------------------------------------------------------------------------------------------ 1. raw files
    # Hypotheses: the files are the ones of the EDA (same row counts), TransactionID is unique, the label is binary,
    # the time covers days 1-182. The contract checks in build_clean_table() stop the script if they are violated;
    # here we print the numbers so that the report documents them.
    rep.section("1. Raw files")
    for p in (tx_path, id_path):
        rep.log(f"{p.name}: {p.stat().st_size / 1e6:.0f} MB, sha256 = {sha256(p)}")
    tx = read_transactions(tx_path)
    idt = read_identity(id_path)
    rep.log(f"transactions: {len(tx):,} rows x {tx.shape[1]} columns | identity: {len(idt):,} rows x {idt.shape[1]}")
    rep.log(f"fraud: {int(tx[TARGET].sum()):,} transactions ({pct(tx[TARGET].mean())})")
    rep.log(f"file sorted by {TIME_COL}: {tx[TIME_COL].is_monotonic_increasing} (no code relies on it)")

    # ------------------------------------------------------------------------------------------------ 2. pipeline
    df = build_clean_table(tx, idt)
    del tx  # free the raw table (about 1 GB); the identity table is still needed for one check below
    rep.log(f"clean table: {len(df):,} rows x {df.shape[1]} columns, {df.memory_usage(deep=True).sum() / 1e6:,.0f} MB")

    # ------------------------------------------------------------------------------------------------ 3. join
    # Hypothesis: identity rows are a subset of transactions and are more often fraud (EDA: 7.8 % vs 2.1 %).
    rep.section("2. Identity join (left join, every transaction kept)")
    for flag, name in ((1, "with identity"), (0, "without identity")):
        part = df[df["has_identity"] == flag]
        rep.log(f"{name:<17}: {len(part):>9,} rows ({pct(len(part) / len(df))}), fraud rate {pct(part[TARGET].mean())}")
    del idt

    # ------------------------------------------------------------------------------------------------ 4. time
    # Hypothesis: days 1 to 182, fraud rate lower in the first month (drift: why a random split would mislead).
    rep.section("3. Time")
    rep.log(f"day range: {df['day'].min()} to {df['day'].max()} ({df['day'].nunique()} distinct days)")
    month = ((df["day"] - 1) // 30 + 1).clip(upper=6)  # 6 periods; the last one absorbs days 181-182
    rates = df.groupby(month)[TARGET].agg(["size", "mean"])
    for m, row in rates.iterrows():
        rep.log(f"  30-day period {m}: {int(row['size']):>7,} rows, fraud {pct(row['mean'])}")

    # ------------------------------------------------------------------------------------------------ 5. cleaning
    # Hypotheses: rare card6 levels are rare (merging them loses nothing), sub-cent amounts are ~10 % and carry signal,
    # key fields of the uid are mostly filled.
    rep.section("4. Cleaning checks")
    rep.log("card6 after merging rare levels:", df["card6"].value_counts(dropna=False).to_dict())
    sub = df["amt_has_sub_cent"] == 1
    rep.log(f"amounts with > 2 decimals: {pct(sub.mean())} of rows; fraud rate {pct(df.loc[sub, TARGET].mean())} "
            f"vs {pct(df.loc[~sub, TARGET].mean())} otherwise")
    amt = df[AMOUNT_COL]
    rep.log(f"amount: min {amt.min():.3f}, median {amt.median():.2f}, max {amt.max():,.2f}")
    for col in ("card1", "addr1", "D1", "P_emaildomain", "DeviceInfo"):
        rep.log(f"missing {col:<14}: {pct(df[col].isna().mean())}")
    rep.log("top e-mail providers:", df["p_email_provider"].value_counts().head(6).to_dict())

    # ------------------------------------------------------------------------------------------------ 6. uid
    # Hypotheses about uid = card1 + addr1 + D1n:
    # (a) it groups transactions of one holder: most uids should keep a single e-mail provider;
    # (b) partial uids (addr1 or D1 missing) are a minority;
    # (c) Vesta's labelling spills forward: once a uid has a fraud, its next transactions are very often fraud too.
    #     If (c) holds, a model can score well just by recognising uids that already had a fraud: this is the
    #     "known customer" effect seen in the prototype, and the reason for the buffer and the known/new report.
    rep.section("5. Approximate customer id (uid = card1 + addr1 + D1n)")
    sizes = df.groupby("uid").size()
    rep.log(f"distinct uid: {len(sizes):,} (card1 alone: {df['card1'].nunique():,})")
    rep.log(f"transactions per uid: median {sizes.median():.0f}, 90th pct {sizes.quantile(0.9):.0f}, "
            f"max {sizes.max():,}; uids seen once: {pct((sizes == 1).mean())}")
    rep.log(f"rows with a partial uid (addr1 or D1 missing): {pct(df['uid_partial'].mean())}")
    rep.log("largest uids (often partial ones that merge several holders):")
    for uid, n in sizes.nlargest(5).items():
        rep.log(f"  {uid}: {n:,} rows")

    multi = df[df["uid"].map(sizes) >= 2].dropna(subset=["P_emaildomain"])
    n_providers = multi.groupby("uid")["p_email_provider"].nunique()
    rep.log(f"(a) uids with >= 2 rows and an e-mail: {pct((n_providers == 1).mean())} keep ONE e-mail provider")

    # (c) For every row: number of frauds of the same uid STRICTLY BEFORE it in time. Sorting by (time, id) defines
    # "before"; ties at the same second are ordered by TransactionID (rare, and only affects this diagnostic).
    d = df.sort_values([TIME_COL, ID_COL])
    prior_frauds = d.groupby("uid")[TARGET].cumsum() - d[TARGET]
    after_first = prior_frauds > 0
    frauds = d[TARGET] == 1
    rep.log(f"(c) share of frauds whose uid already had an earlier fraud: {pct(after_first[frauds].mean())}")
    rep.log(f"    fraud rate of rows AFTER a first fraud of their uid: {pct(d.loc[after_first, TARGET].mean())} "
            f"({after_first.sum():,} rows) vs {pct(d.loc[~after_first, TARGET].mean())} otherwise")
    full_uid = d["uid_partial"] == 0
    rep.log(f"    same, complete uids only: {pct(d.loc[after_first & full_uid, TARGET].mean())}")
    del d

    # ------------------------------------------------------------------------------------------------ 7. split
    # Hypotheses: blocks have the expected sizes and fraud rates (prototype: test base rate 3.48 %); a large share of
    # valid/test transactions come from uids already seen in train (prototype: 43 % of test).
    rep.section("6. Temporal split (configs/split.yaml)")
    split = TemporalSplit.from_yaml()
    rep.log(f"train days {split.train}, valid days {split.valid}, test days {split.test}, "
            f"min buffer {split.min_gap_days} days")
    block = split.assign(df["day"])
    for name in ("train", "valid", "test", UNUSED):
        part = df[block == name]
        if len(part):
            days = f"{part['day'].min()}-{part['day'].max()}"
            if name == UNUSED:  # buffer days are not contiguous: list them
                days = str([int(x) for x in sorted(part["day"].unique())])
            rep.log(f"{name:<7}: {len(part):>8,} rows, fraud {pct(part[TARGET].mean())}, days {days}")
    train_uids = set(df.loc[block == "train", "uid"])
    train_cards = set(df.loc[block == "train", "card1"])
    for name in ("valid", "test"):
        part = df[block == name]
        known = part["uid"].isin(train_uids)
        rep.log(f"{name}: {pct(known.mean())} of rows from a uid seen in train "
                f"(fraud {pct(part.loc[known, TARGET].mean())} known vs {pct(part.loc[~known, TARGET].mean())} new); "
                f"card1 seen in train: {pct(part['card1'].isin(train_cards).mean())}")

    # ------------------------------------------------------------------------------------------------ 8. save
    # The whole table is saved (buffer rows included, no `block` column): the split is recomputed from
    # configs/split.yaml by each step, so the YAML stays the single source of truth.
    rep.section("7. Output")
    out = repo_path(OUTPUT)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    rep.log(f"written {OUTPUT}: {out.stat().st_size / 1e6:,.0f} MB, {len(df):,} rows, {df.shape[1]} columns")
    rep.log(f"pandas {pd.__version__}; run time {time.time() - t0:.0f} s")
    rep.save()


if __name__ == "__main__":
    main()
