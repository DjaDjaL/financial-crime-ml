"""Quick data exploration for projects 2A (IEEE-CIS), 2B (IBM AML) and the audit AI module (ECB).
Run from the financial-crime-ml folder:  uv run python notebooks/explore_data.py
The summary is written to reports/explore_data.txt.
"""

from pathlib import Path
import traceback
import polars as pl

pl.Config.set_tbl_rows(25)
pl.Config.set_tbl_cols(12)
OUT = Path("reports/explore_data.txt")
OUT.parent.mkdir(exist_ok=True)
lines = []


def log(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    lines.append(text)
    OUT.write_text("\n".join(lines), encoding="utf-8")  # written as we go


def profile(name, df, date_col=None, cats=()):
    log(f"\n===== {name} =====")
    log("rows, columns:", df.shape)
    log("columns and types:", dict(zip(df.columns[:60], [str(t) for t in df.dtypes[:60]])))
    log(df.head(5))
    nulls = df.null_count()
    missing = [(c, round(nulls[c][0] / df.height, 3)) for c in df.columns if nulls[c][0] > 0]
    log("columns with missing values (top 25):", sorted(missing, key=lambda x: -x[1])[:25])
    log("number of columns with missing values:", len(missing))
    if date_col and date_col in df.columns:
        log("min / max", date_col, ":", df[date_col].min(), "/", df[date_col].max())
    for c in cats:
        if c in df.columns:
            log(f"\nvalues of {c} (distinct = {df[c].n_unique()}):")
            log(df[c].value_counts(sort=True).head(20))


def run_section(title, func):
    try:
        func()
    except Exception:
        log(f"\n!!! error in section {title}:")
        log(traceback.format_exc())


# ---------------------------------------------------------------- 2B: IBM AML HI-Small
IBM = Path("data/raw/ibm_aml")


def ibm_transactions():
    path = IBM / "HI-Small_Trans.csv"
    if not path.exists():
        log("\n(HI-Small_Trans.csv not found)")
        return
    df = pl.read_csv(path, infer_schema_length=10000)
    # the file has two columns named "Account": sender then receiver
    cols = list(df.columns)
    i, j = [k for k, c in enumerate(cols) if c.startswith("Account")][:2]
    df = df.rename({cols[i]: "From Account", cols[j]: "To Account"})
    df = df.with_columns(pl.col("Timestamp").str.strptime(pl.Datetime, "%Y/%m/%d %H:%M").alias("ts"))

    profile(
        "IBM HI-Small (transactions)",
        df,
        "ts",
        ["Payment Format", "Payment Currency", "Receiving Currency", "Is Laundering"],
    )

    log("\nfile sorted by time?", df["ts"].is_sorted())
    daily = df.with_columns(pl.col("ts").dt.date().alias("day"))
    log("\ntransactions and laundering per day:")
    log(daily.group_by("day").agg(pl.len().alias("n"), pl.col("Is Laundering").sum().alias("laundering")).sort("day"))

    self_tx = (pl.col("From Bank") == pl.col("To Bank")) & (pl.col("From Account") == pl.col("To Account"))
    log("\nself-transactions (same bank and same account):", df.filter(self_tx).height)
    log("of which Reinvestment:", df.filter(self_tx & (pl.col("Payment Format") == "Reinvestment")).height)
    log(
        "Reinvestment that is not a self-transaction:",
        df.filter(~self_tx & (pl.col("Payment Format") == "Reinvestment")).height,
    )

    log("\ndistinct accounts (account number only):", pl.concat([df["From Account"], df["To Account"]]).n_unique())
    key = pl.concat(
        [
            df.select(pl.format("{}_{}", "From Bank", "From Account")).to_series(),
            df.select(pl.format("{}_{}", "To Bank", "To Account")).to_series(),
        ]
    )
    log("distinct accounts (bank + account number):", key.n_unique())
    log("distinct banks:", pl.concat([df["From Bank"], df["To Bank"]]).n_unique())

    log(
        "\npayment currency differs from receiving currency:",
        df.filter(pl.col("Payment Currency") != pl.col("Receiving Currency")).height,
    )
    log(
        "amount paid differs from amount received (same currency):",
        df.filter(
            (pl.col("Payment Currency") == pl.col("Receiving Currency"))
            & (pl.col("Amount Paid") != pl.col("Amount Received"))
        ).height,
    )
    log("\namount paid (describe):")
    log(df["Amount Paid"].describe())
    log("amounts paid <= 1:", df.filter(pl.col("Amount Paid") <= 1).height)

    log("\nlaundering rate by payment format:")
    log(
        df.group_by("Payment Format")
        .agg(pl.len().alias("n"), pl.col("Is Laundering").mean().alias("rate"))
        .sort("rate", descending=True)
    )
    log("\nexact duplicate rows:", df.height - df.unique().height)


def ibm_patterns():
    path = IBM / "HI-Small_Patterns.txt"
    if not path.exists():
        log("\n(HI-Small_Patterns.txt not found)")
        return
    text = path.read_text(encoding="utf-8", errors="replace").splitlines()
    log("\n===== HI-Small_Patterns.txt =====")
    log("number of lines:", len(text))
    log("first 15 lines:")
    for line in text[:15]:
        log("   ", line)
    starts = [line for line in text if line.startswith("BEGIN")]
    log("number of patterns (BEGIN lines):", len(starts))
    counts = {}
    for line in starts:
        kind = line.split("-")[-1].strip() if "-" in line else line
        counts[kind] = counts.get(kind, 0) + 1
    log("patterns by type:", dict(sorted(counts.items(), key=lambda x: -x[1])))


def ibm_other_files():
    others = [
        x.name
        for x in IBM.glob("*")
        if x.suffix in (".csv", ".txt") and x.name not in ("HI-Small_Trans.csv", "HI-Small_Patterns.txt")
    ]
    log("\nother files in data/raw/ibm_aml:", others)
    for name in others:
        if name.endswith(".csv"):
            profile(f"IBM {name}", pl.read_csv(IBM / name, infer_schema_length=10000))


# ---------------------------------------------------------------- 2A: IEEE-CIS
IEEE = Path("data/raw/ieee")


def ieee_transactions():
    path = IEEE / "train_transaction.csv"
    if not path.exists():
        log("\n(train_transaction.csv not found)")
        return
    tr = pl.read_csv(path, infer_schema_length=10000)
    profile(
        "IEEE train_transaction", tr, "TransactionDT", ["isFraud", "ProductCD", "card4", "card6", "P_emaildomain", "M4"]
    )
    span = (tr["TransactionDT"].max() - tr["TransactionDT"].min()) / 86400
    log("\ntime span (days):", round(span, 1))
    log("fraud rate:", round(tr["isFraud"].mean(), 4))
    log("sorted by TransactionDT?", tr["TransactionDT"].is_sorted())
    tr = tr.with_columns((pl.col("TransactionDT") // 86400).alias("day"))
    by_month = (
        tr.with_columns((pl.col("day") // 30).alias("month"))
        .group_by("month")
        .agg(pl.len().alias("n"), pl.col("isFraud").mean().alias("fraud_rate"))
        .sort("month")
    )
    log("\nby 30-day block:")
    log(by_month)
    log("\nTransactionAmt (describe):")
    log(tr["TransactionAmt"].describe())
    log("amounts with more than 2 decimals:", tr.filter((pl.col("TransactionAmt") * 100).round(6) % 1 != 0).height)
    log("distinct card1:", tr["card1"].n_unique())
    families = {f: [c for c in tr.columns if c.startswith(f) and c[1:].isdigit()] for f in "CDMV"}
    log("number of columns per family:", {k: len(v) for k, v in families.items()})
    log("missing rate of D columns:", {c: round(tr[c].null_count() / tr.height, 3) for c in families["D"]})


def ieee_identity():
    path = IEEE / "train_identity.csv"
    if not path.exists():
        log("\n(train_identity.csv not found)")
        return
    idt = pl.read_csv(path, infer_schema_length=10000)
    profile("IEEE train_identity", idt, None, ["DeviceType", "id_30", "id_31"])
    tr_path = IEEE / "train_transaction.csv"
    if tr_path.exists():
        ids = pl.read_csv(tr_path, columns=["TransactionID", "isFraud"])
        joined = ids.join(
            idt.select("TransactionID").with_columns(pl.lit(1).alias("has_identity")), on="TransactionID", how="left"
        )
        log("\nshare of transactions with identity data:", round(joined["has_identity"].is_not_null().mean(), 3))
        log("fraud rate with / without identity:")
        log(joined.group_by(pl.col("has_identity").is_not_null().alias("identity")).agg(pl.col("isFraud").mean()))


# ---------------------------------------------------------------- Audit AI module: ECB
AUDIT = Path("../audit-risk-radar/data/raw")


def ecb_speeches():
    files = list((AUDIT / "ecb_speeches").glob("*.csv"))
    if not files:
        log("\n(no CSV in audit-risk-radar/data/raw/ecb_speeches)")
        return
    s = pl.read_csv(files[0], separator="|", infer_schema_length=10000, truncate_ragged_lines=True, quote_char=None)
    if "contents" in s.columns:
        s = s.with_columns(pl.col("contents").str.len_chars().alias("length"))
    profile(f"ECB speeches ({files[0].name})", s, "date", ["speakers"])
    if "length" in s.columns:
        log("\nspeech length (characters):")
        log(s["length"].describe())
        log("empty or near-empty speeches (< 200 characters):", s.filter(pl.col("length") < 200).height)
    if "date" in s.columns:
        log("\nspeeches per year:")
        log(
            s.with_columns(pl.col("date").cast(pl.Utf8).str.slice(0, 4).alias("year"))
            .group_by("year")
            .len()
            .sort("year")
        )
        if "contents" in s.columns:
            for word in ["climate", "cyber", "ICT", "geopolitic", "artificial intelligence", "credit risk"]:
                log(f"speeches mentioning '{word}':", s.filter(pl.col("contents").str.contains("(?i)" + word)).height)


def ecb_priorities():
    folder = AUDIT / "ecb_priorities"
    files = sorted(folder.glob("*")) if folder.exists() else []
    log("\n===== ECB supervisory priorities =====")
    log("files:", [(x.name, round(x.stat().st_size / 1e3), "KB") for x in files])


for title, func in [
    ("IBM transactions", ibm_transactions),
    ("IBM patterns", ibm_patterns),
    ("IBM other files", ibm_other_files),
    ("IEEE transactions", ieee_transactions),
    ("IEEE identity", ieee_identity),
    ("ECB speeches", ecb_speeches),
    ("ECB priorities", ecb_priorities),
]:
    run_section(title, func)

log("\n-> summary written to", OUT)
