"""Project 2B on HI-Medium: the step-1 data logic of `fincrime.aml.data`, written with PySpark.

Why a second implementation
---------------------------
`fincrime.aml.data` (pandas) was written and validated on HI-Small (5 million rows). HI-Medium has 32 million rows:
reading, checking and joining it is exactly the kind of work Spark is made for (step-1 document, part I). The LOGIC is
unchanged and reused wherever it does not touch the big table:
- header checks, column names, the accounts-column matching and the patterns parser are imported from `data.py`
  (they read a few lines or a 2 MB text file: plain Python is the right tool);
- every operation on the 32 million transactions is rewritten with Spark DataFrames.
tests/test_aml_spark.py checks that both implementations give the same results on the same small files
(it is skipped automatically where PySpark or Java is not installed).

Spark vocabulary used below
---------------------------
- `F` = `pyspark.sql.functions`: column expressions (`F.col`, `F.when`, `F.sum`, `F.regexp_replace`, ...).
- `T` = `pyspark.sql.types`: column types for explicit schemas (`StringType`, `DoubleType`, `TimestampNTZType`, ...).
- `df.agg(...)` / `df.groupBy(...).agg(...)`: aggregations; `.first()` / `.collect()` bring the (small) result back
  to Python as Row objects (`row.asDict()` turns one into a dictionary).
- `F.broadcast(small_df)`: tells Spark to copy a small table to every task instead of shuffling the big one (fast
  joins of 32 million transactions with the 35 thousand pattern rows).
- `left_semi` join: keeps the rows of the left table that have a match on the right, without adding columns.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import pandas as pd

from fincrime.aml.data import (
    MATCH_COLS,
    TARGET,
    TX_COLS,
    check_tx_header,
    match_account_columns,
    parse_patterns,
    raw_header,
)

TIME_PATTERN = "yyyy/MM/dd HH:mm"  # Spark's (Java) spelling of the format "%Y/%m/%d %H:%M"
ENTITY_TYPE_REGEX = r"^\s*([^#\d]*?)\s*(?:#|\d|$)"  # same regex as data.entity_type


def _imports() -> tuple[Any, Any]:
    """Import pyspark lazily, so that this module can be imported (and its docstring read) without Spark."""
    from pyspark.sql import functions as F
    from pyspark.sql import types as T

    return F, T


# ------------------------------------------------------------------------------------------------ keys
def normalise_bank(col: Any) -> Any:
    """Bank identifier without leading zeros when it is all digits ("010" -> "10", "000" -> "0"), else unchanged.

    Regex "^0+(?=.)": one or more zeros at the start, followed by at least one character (the "(?=.)" lookahead keeps
    the last character, so "000" becomes "0" and never the empty string). Same result as data.normalise_bank.
    """
    F, _ = _imports()
    c = F.trim(col)
    return F.when(c.rlike("^[0-9]+$"), F.regexp_replace(c, "^0+(?=.)", "")).otherwise(c)


def account_key(bank: Any, account: Any) -> Any:
    """Account identifier = normalised bank + "|" + account number (as in data.account_key)."""
    F, _ = _imports()
    return F.concat_ws("|", normalise_bank(bank), F.trim(account))


# ------------------------------------------------------------------------------------------------ transactions
def read_transactions(spark: Any, path: str | Path) -> Any:
    """Read the transactions CSV with our column names and types.

    - The header is checked in Python first (data.check_tx_header): exact 11 names, in order.
    - `schema=` with `header=True`: Spark skips the header line and names the columns by POSITION with our names,
      which also solves the two columns both called "Account".
    - Everything is read as text, then converted with try_cast: a malformed number becomes null, and the contract
      below counts the nulls and stops the pipeline (a plain cast would crash the job without saying which column).
    """
    F, T = _imports()
    check_tx_header(raw_header(path))
    schema = T.StructType([T.StructField(c, T.StringType(), True) for c in TX_COLS])
    raw = spark.read.csv(str(path), header=True, schema=schema, enforceSchema=True)
    # try_cast / try_to_timestamp: Spark 4 runs in ANSI mode by default, where a plain cast of "abc" to a number
    # STOPS the job. The try_ versions return null instead, and our data contract then counts and reports the nulls.
    def num(c: str) -> Any:
        return F.expr(f"try_cast({c} AS DOUBLE)").alias(c)

    return raw.select(
        F.expr(f"try_to_timestamp(trim(timestamp), '{TIME_PATTERN}')").alias("timestamp"),
        F.trim("from_bank").alias("from_bank"),
        F.trim("from_account").alias("from_account"),
        F.trim("to_bank").alias("to_bank"),
        F.trim("to_account").alias("to_account"),
        num("amount_received"),
        F.trim("receiving_currency").alias("receiving_currency"),
        num("amount_paid"),
        F.trim("payment_currency").alias("payment_currency"),
        F.trim("payment_format").alias("payment_format"),
        F.expr(f"try_cast({TARGET} AS INT)").alias(TARGET),
    )


def contract_counts(df: Any) -> dict[str, int]:
    """One pass over the table: rows, missing values per column, non-binary labels, negative amounts."""
    F, _ = _imports()
    aggs = [F.count(F.lit(1)).alias("rows")]
    aggs += [F.sum(F.col(c).isNull().cast("int")).alias(f"null_{c}") for c in TX_COLS]
    aggs += [
        F.sum((F.col(TARGET).isNotNull() & ~F.col(TARGET).isin(0, 1)).cast("int")).alias("bad_label"),
        F.sum(((F.col("amount_paid") < 0) | (F.col("amount_received") < 0)).cast("int")).alias("negative_amount"),
    ]
    row = df.agg(*aggs).first().asDict()
    return {k: int(v or 0) for k, v in row.items()}


def validate_counts(counts: dict[str, int]) -> None:
    """Data contract: stop if the table is empty, has missing values, a non-binary label or negative amounts."""
    problems = []
    if counts["rows"] == 0:
        problems.append("no rows")
    nulls = {k: v for k, v in counts.items() if k.startswith("null_") and v > 0}
    if nulls:
        problems.append(f"missing values: {nulls}")
    if counts["bad_label"]:
        problems.append("label is not binary")
    if counts["negative_amount"]:
        problems.append("negative amounts")
    if problems:
        raise ValueError("Transactions data contract violated: " + "; ".join(problems))


def add_derived_columns(df: Any, first_day: dt.date | None = None) -> Any:
    """Same derived columns as data.add_derived_columns: keys, day, hour, self_transfer, same_bank, cross_currency.

    `day` = whole days since the first calendar day of the data (F.datediff between dates). `first_day` can be given
    (tests); otherwise it is computed with one small aggregation.
    """
    F, _ = _imports()
    if first_day is None:
        first_day = df.agg(F.min(F.to_date("timestamp"))).first()[0]
    out = (
        df.withColumn("from_key", account_key(F.col("from_bank"), F.col("from_account")))
        .withColumn("to_key", account_key(F.col("to_bank"), F.col("to_account")))
        .withColumn("day", F.datediff(F.to_date("timestamp"), F.lit(first_day)).cast("short"))
        .withColumn("hour", F.hour("timestamp").cast("byte"))
    )
    return (
        out.withColumn("self_transfer", (F.col("from_key") == F.col("to_key")).cast("byte"))
        .withColumn("same_bank", (normalise_bank(F.col("from_bank")) == normalise_bank(F.col("to_bank"))).cast("byte"))
        .withColumn("cross_currency", (F.col("payment_currency") != F.col("receiving_currency")).cast("byte"))
    )


# ------------------------------------------------------------------------------------------------ accounts
def read_accounts(spark: Any, path: str | Path) -> tuple[Any, dict[str, str]]:
    """Accounts file -> columns key, bank, account, entity_id, entity_name (when present), + the column mapping."""
    F, T = _imports()
    header = raw_header(path)
    mapping = match_account_columns(header)  # same name matching as data.read_accounts
    if "bank" not in mapping or "account" not in mapping:
        raise ValueError(f"Cannot identify bank / account columns in the accounts file. Header: {header}")
    schema = T.StructType([T.StructField(h, T.StringType(), True) for h in header])
    raw = spark.read.csv(str(path), header=True, schema=schema, enforceSchema=True)
    acc = raw.select(*[F.trim(F.col(col)).alias(logical) for logical, col in mapping.items()])
    return acc.withColumn("key", account_key(F.col("bank"), F.col("account"))), mapping


def attach_entities(df: Any, acc: Any) -> Any:
    """from_ / to_ entity id and type, by two left joins on the account key (as data.attach_entities).

    A duplicated account key would duplicate transactions in a join: it is checked first and stops the pipeline.
    """
    F, _ = _imports()
    dup = acc.groupBy("key").count().filter(F.col("count") > 1).count()
    if dup:
        raise ValueError(f"{dup} duplicated account keys in the accounts file")
    lookup = acc.select("key", "entity_id", *(["entity_name"] if "entity_name" in acc.columns else []))
    if "entity_name" in lookup.columns:
        lookup = lookup.withColumn(
            "entity_type", F.trim(F.regexp_extract("entity_name", ENTITY_TYPE_REGEX, 1))
        ).drop("entity_name")
    out = df
    for side in ("from", "to"):
        renamed = lookup.select(
            F.col("key").alias(f"{side}_key"), *[F.col(c).alias(f"{side}_{c}") for c in lookup.columns if c != "key"]
        )
        out = out.join(renamed, on=f"{side}_key", how="left")
    same = F.coalesce(F.col("from_entity_id") == F.col("to_entity_id"), F.lit(False))
    return out.withColumn("same_entity", same.cast("byte"))


# ------------------------------------------------------------------------------------------------ patterns
def patterns_to_spark(spark: Any, pat: pd.DataFrame) -> Any:
    """The parsed patterns table (pandas, small) -> Spark, through plain Python tuples (no pandas bridge)."""
    _, T = _imports()
    schema = T.StructType(
        [T.StructField("timestamp", T.TimestampNTZType(), False)]
        + [T.StructField(c, T.StringType(), False) for c in ("from_bank", "from_account", "to_bank", "to_account")]
        + [T.StructField("amount_received", T.DoubleType(), False), T.StructField("receiving_currency", T.StringType())]
        + [T.StructField("amount_paid", T.DoubleType(), False), T.StructField("payment_currency", T.StringType())]
        + [T.StructField("payment_format", T.StringType()), T.StructField(TARGET, T.IntegerType())]
        + [T.StructField("attempt_id", T.IntegerType()), T.StructField("pattern_type", T.StringType())]
        + [T.StructField("pattern_detail", T.StringType())]
    )
    rows = [
        (
            r.timestamp.to_pydatetime(), r.from_bank.strip(), r.from_account.strip(), r.to_bank.strip(),
            r.to_account.strip(), float(r.amount_received), r.receiving_currency.strip(), float(r.amount_paid),
            r.payment_currency.strip(), r.payment_format.strip(), int(r.is_laundering), int(r.attempt_id),
            str(r.pattern_type), str(r.pattern_detail),
        )
        for r in pat.itertuples(index=False)
    ]  # fmt: skip
    return spark.createDataFrame(rows, schema=schema)


def read_patterns(spark: Any, path: str | Path) -> tuple[pd.DataFrame, Any, dict[str, int]]:
    """Parse with the validated Python parser (data.parse_patterns), then convert to Spark."""
    pat, counts = parse_patterns(path)
    return pat, patterns_to_spark(spark, pat), counts


def match_patterns(df: Any, pat_sdf: Any) -> tuple[Any, dict[str, int]]:
    """Attach attempt_id / pattern_type / pattern_detail by an exact match on the 10 non-label fields.

    Banks are normalised on both sides; the small patterns table is broadcast. Unmatched transactions get
    attempt_id = -1 (as in data.match_patterns).
    """
    F, _ = _imports()
    keyed = pat_sdf.withColumn("from_bank", normalise_bank(F.col("from_bank"))).withColumn(
        "to_bank", normalise_bank(F.col("to_bank"))
    )
    n_rows = keyed.count()
    keyed = keyed.dropDuplicates(MATCH_COLS).select(*MATCH_COLS, "attempt_id", "pattern_type", "pattern_detail")
    n_unique = keyed.count()
    left = df.withColumn("_fb", normalise_bank(F.col("from_bank"))).withColumn("_tb", normalise_bank(F.col("to_bank")))
    right = keyed.withColumnRenamed("from_bank", "_fb").withColumnRenamed("to_bank", "_tb")
    on = [{"from_bank": "_fb", "to_bank": "_tb"}.get(c, c) for c in MATCH_COLS]
    found = right.join(left.select(*on), on=on, how="left_semi").count()
    out = left.join(F.broadcast(right), on=on, how="left").drop("_fb", "_tb")
    out = out.withColumn("attempt_id", F.coalesce(F.col("attempt_id"), F.lit(-1)).cast("int"))
    counts = {"pattern_rows": n_rows, "ambiguous_pattern_rows": n_rows - n_unique,
              "pattern_rows_not_found": n_unique - found}  # fmt: skip
    return out, counts


# ------------------------------------------------------------------------------------------------ USD
def usd_rates(df: Any, min_count: int = 20) -> pd.DataFrame:
    """Value of one unit of each currency in USD, from cross-currency transactions (same rule as data.usd_rates).

    The median per currency pair is `F.percentile_approx(ratio, 0.5, 100000)`: an approximate median (exact medians
    need a full sort per group, costly on big data); with accuracy 100,000 the error is far below the rounding of
    amounts. The result is a small pandas table (one row per currency) built from collected Rows.
    """
    F, _ = _imports()
    x = df.filter((F.col("cross_currency") == 1) & (F.col("amount_paid") > 0)).withColumn(
        "ratio", F.col("amount_received") / F.col("amount_paid")
    )
    pairs = (
        x.groupBy("payment_currency", "receiving_currency")
        .agg(F.percentile_approx("ratio", 0.5, 100000).alias("median"), F.count(F.lit(1)).alias("n"))
        .collect()
    )
    to_usd = {r.payment_currency: (r.median, r.n) for r in pairs if r.receiving_currency == "US Dollar"}
    from_usd = {r.receiving_currency: (r.median, r.n) for r in pairs if r.payment_currency == "US Dollar"}
    cur_rows = df.select(F.col("payment_currency").alias("c")).union(df.select("receiving_currency")).distinct()
    currencies = sorted(r.c for r in cur_rows.collect())
    rows = []
    for c in currencies:
        d, nd = to_usd.get(c, (float("nan"), 0))
        m, ni = from_usd.get(c, (float("nan"), 0))
        i = 1.0 / m if ni and m else float("nan")
        if c == "US Dollar":
            rate, source = 1.0, "definition"
        elif nd >= min_count:
            rate, source = d, "direct"
        elif ni >= min_count:
            rate, source = i, "inverse"
        else:
            rate, source = float("nan"), "none"
        rows.append({"currency": c, "usd_per_unit": rate, "source": source, "direct": d, "n_direct": nd,
                     "inverse": i, "n_inverse": ni})  # fmt: skip
    out = pd.DataFrame(rows).set_index("currency")
    out["direct_vs_inverse_gap"] = (out["direct"] / out["inverse"] - 1).abs()
    return out


def add_amount_usd(df: Any, rates: pd.DataFrame) -> Any:
    """amount_usd = amount_paid x USD value of the payment currency. Raises if a currency has no rate."""
    F, _ = _imports()
    missing = rates.index[rates["usd_per_unit"].isna()].tolist()
    if missing:
        raise ValueError(f"No USD rate for: {missing}")
    pairs = []
    for cur, rate in rates["usd_per_unit"].items():
        pairs += [F.lit(cur), F.lit(float(rate))]
    mapping = F.create_map(*pairs)  # a literal dictionary inside the Spark plan
    return df.withColumn("amount_usd", F.col("amount_paid") * mapping[F.col("payment_currency")])


def implied_rates(df: Any, min_count: int = 50) -> pd.DataFrame:
    """Per currency pair: count, approximate median rate, coefficient of variation (as data.implied_rates)."""
    F, _ = _imports()
    x = df.filter((F.col("cross_currency") == 1) & (F.col("amount_paid") > 0)).withColumn(
        "ratio", F.col("amount_received") / F.col("amount_paid")
    )
    rows = (
        x.groupBy("payment_currency", "receiving_currency")
        .agg(
            F.count(F.lit(1)).alias("n"),
            F.percentile_approx("ratio", 0.5, 100000).alias("median_rate"),
            (F.stddev("ratio") / F.mean("ratio")).alias("cv"),
        )
        .filter(F.col("n") >= min_count)
        .collect()
    )
    out = pd.DataFrame([r.asDict() for r in rows])
    if out.empty:
        return out
    return out.set_index(["payment_currency", "receiving_currency"]).sort_values("n", ascending=False)


# ------------------------------------------------------------------------------------------------ exploration helper
def rate_table(df: Any, by: str | list[str], total_rows: int, total_laundering: int) -> pd.DataFrame:
    """Rows, laundering, shares and laundering rate per group (as the step-1 `rate_table`), computed by Spark."""
    F, _ = _imports()
    keys = [by] if isinstance(by, str) else list(by)
    rows = df.groupBy(*keys).agg(F.count(F.lit(1)).alias("rows"), F.sum(TARGET).alias("laundering")).collect()
    t = pd.DataFrame([r.asDict() for r in rows]).set_index(keys)
    t["laundering"] = t["laundering"].fillna(0).astype("int64")
    t["share_rows_%"] = 100 * t["rows"] / total_rows
    t["laundering_rate_%"] = 100 * t["laundering"] / t["rows"]
    t["share_of_laundering_%"] = 100 * t["laundering"] / max(1, total_laundering)
    return t.sort_values("rows", ascending=False)
