"""Project 2B, step 1 on HI-Medium (32 million transactions) with PySpark: read, check, join, measure.

Run from the repository root (after `uv sync --extra aml` and the Java / Hadoop setup of the step-1 document, part I2):
    uv run python scripts/p2b_01_prepare_data_spark.py
Reads:   data/raw/ibm_aml/HI-Medium_Trans.csv, HI-Medium_Patterns.txt, HI-Medium_accounts.csv (configs/paths.yaml)
Writes:  data/interim/medium/aml_clean.parquet      one row per transaction (a FOLDER of parquet files, one
                                                    sub-folder per day: Spark writes in parallel, one file per task)
         data/interim/medium/aml_patterns.parquet   the parsed patterns file
         reports/p2b_01_prepare_data_medium.txt     everything printed below
         reports/figures/p2b_01m_*.png              three figures (not versioned)

Same questions as the HI-Small script (scripts/p2b_01_prepare_data.py, sections 1 to 9), plus:
 - section 6 now also converts amounts to USD (it was step 2 on Small; it belongs with data preparation);
 - section 10 (NEW): does laundering money follow the amounts, or does everything leaving a "dirty" account become
   laundering? (question raised after step 2 on Small, step-2 document, part E);
 - section 11 (NEW): days that look like the end-of-simulation tail found on Small (laundering rate >> usual).

How the work is organised (the usual pattern with Spark)
--------------------------------------------------------
1. Build the clean table lazily (read, derived columns, entities, patterns, USD): nothing runs yet.
2. Write it ONCE to parquet (one action that runs the whole plan).
3. Read the parquet back and run all the exploration aggregations on it: parquet is columnar and compressed, so each
   aggregation reads only the columns it needs, instead of re-parsing a 2.9 GB CSV every time.
Every aggregation returns a small result to Python with `collect()`; tables are printed with pandas (built from
those small results, never with Spark's pandas bridge).
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from fincrime.aml import spark_data as sd  # noqa: E402
from fincrime.aml.data import TARGET, head_lines, raw_header  # noqa: E402
from fincrime.common.config import load_yaml, repo_path  # noqa: E402
from fincrime.common.report import TextReport  # noqa: E402
from fincrime.common.spark import get_spark  # noqa: E402

FIG_DIR = "reports/figures"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pct(x: float) -> str:
    return f"{100 * x:.3f} %"


def fmt(t: pd.DataFrame) -> str:
    return t.to_string(float_format=lambda v: f"{v:,.3f}")


def main() -> None:
    from pyspark.sql import functions as F  # imported here: the module docstring stays readable without pyspark

    rep = TextReport("p2b_01_prepare_data_medium")
    t0 = time.time()
    paths = load_yaml("configs/paths.yaml")["ibm_aml_medium"]
    tx_path, pat_path, acc_path = (repo_path(paths[k]) for k in ("transactions", "patterns", "accounts"))
    out_dir = repo_path(paths["interim"])
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_path(FIG_DIR).mkdir(parents=True, exist_ok=True)

    spark = get_spark("p2b_01_prepare_data_medium")
    rep.section("0. Spark session")
    conf = spark.sparkContext.getConf()
    rep.log(f"Spark {spark.version} | master {conf.get('spark.master')} | cores {spark.sparkContext.defaultParallelism}"
            f" | driver memory {conf.get('spark.driver.memory')} | UI http://localhost:4040 while running")

    # -------------------------------------------------------------------------------------------- 1. raw files
    rep.section("1. Raw files (fingerprints and first lines, before any parsing)")
    for p in (tx_path, pat_path, acc_path):
        rep.log(f"{p.name}: {p.stat().st_size / 1e6:,.1f} MB, sha256 = {sha256(p)}")
        for line in head_lines(p, n=3):
            rep.log(f"    | {line}")

    # -------------------------------------------------------------------------------------------- 2. contract
    rep.section("2. Transactions: read and data contract")
    tx = sd.read_transactions(spark, tx_path).cache()  # kept in memory (spilled to disk if needed): read the CSV once
    rep.log(f"input partitions (pieces read in parallel): {tx.rdd.getNumPartitions()}")
    counts = sd.contract_counts(tx)
    sd.validate_counts(counts)
    n_rows = counts["rows"]
    rep.log(f"rows: {n_rows:,} | missing values: none | labels binary | no negative amount")
    n_dup = n_rows - tx.dropDuplicates().count()
    rep.log(f"fully identical rows: {n_dup:,} (kept; on Small they were 9, most likely simulator duplicates)")

    # -------------------------------------------------------------------------------------------- build + write
    rep.section("Build the clean table and write it once")
    acc, mapping = sd.read_accounts(spark, acc_path)
    rep.log(f"accounts file header: {raw_header(acc_path)} | mapping: {mapping}")
    df = sd.add_derived_columns(tx)
    rates = sd.usd_rates(df)  # computed before the joins: only needs the transactions themselves
    df = sd.attach_entities(df, acc)
    pat_pd, pat_sdf, pcounts = sd.read_patterns(spark, pat_path)
    rep.log(f"patterns parser counts: {pcounts}")
    df, mcounts = sd.match_patterns(df, pat_sdf)
    rep.log(f"patterns matching: {mcounts}")
    df = sd.add_amount_usd(df, rates)
    t1 = time.time()
    clean_path = out_dir / "aml_clean.parquet"
    df.write.mode("overwrite").partitionBy("day").parquet(str(clean_path))
    pat_pd.to_parquet(out_dir / "aml_patterns.parquet", index=False)
    tx.unpersist()
    rep.log(f"written {clean_path.relative_to(repo_path('.'))} in {time.time() - t1:,.0f} s")
    df = spark.read.parquet(str(clean_path))  # from now on, every aggregation reads the columnar copy
    n_l = df.agg(F.sum(TARGET)).first()[0]
    rep.log(f"rows: {df.count():,} | laundering: {n_l:,} ({pct(n_l / n_rows)}), i.e. 1 in {n_rows / n_l:,.0f}")
    rep.log("(IBM paper, Table 4, HI-Medium: ~32M transactions, ~35K laundering, 1 in 905)")

    # -------------------------------------------------------------------------------------------- 3. time
    rep.section("3. Time span and laundering by day")
    span = df.agg(F.min("timestamp").alias("first"), F.max("timestamp").alias("last"),
                  F.countDistinct("timestamp").alias("n_ts")).first()  # fmt: skip
    rep.log(f"first: {span['first']} | last: {span['last']} | distinct timestamps: {span['n_ts']:,}")
    by_day = sd.rate_table(df, "day", n_rows, n_l).sort_index()
    first_date = pd.Timestamp(span["first"]).normalize()
    dates = [first_date + pd.Timedelta(days=int(d)) for d in by_day.index]
    by_day.insert(0, "date", [d.strftime("%Y-%m-%d %a") for d in dates])
    rep.log(fmt(by_day))
    by_hour = sd.rate_table(df, "hour", n_rows, n_l)
    rep.log(f"laundering rate by hour (min / max): {by_hour['laundering_rate_%'].min():.3f} % / "
            f"{by_hour['laundering_rate_%'].max():.3f} %")

    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
    labels = [d.strftime("%d %a") for d in dates]
    ax[0].bar(labels, by_day["rows"] / 1e6, color="#4C72B0")
    ax[0].set_title("Transactions per day (millions)")
    ax[1].bar(labels, by_day["laundering_rate_%"], color="#DD8452")
    ax[1].set_title("Laundering rate per day (%)")
    ax[1].set_yscale("log")
    for a in ax:
        a.tick_params(axis="x", rotation=70, labelsize=7)
    fig.tight_layout()
    fig.savefig(repo_path(FIG_DIR) / "p2b_01m_by_day.png", dpi=130)
    plt.close(fig)

    # -------------------------------------------------------------------------------------------- 4. accounts
    rep.section("4. Accounts, banks and entities")
    keys = df.select(F.col("from_key").alias("k")).union(df.select("to_key")).distinct()
    numbers = df.select(F.col("from_account").alias("n")).union(df.select("to_account")).distinct()
    n_keys, n_numbers = keys.count(), numbers.count()
    rep.log(f"distinct accounts, key = bank + number: {n_keys:,} | number alone: {n_numbers:,}")
    senders = df.select("from_key").distinct()
    receivers = df.select("to_key").distinct()
    rep.log(f"senders: {senders.count():,} | receivers: {receivers.count():,} | "
            f"only receive: {receivers.join(senders, receivers.to_key == senders.from_key, 'left_anti').count():,} | "
            f"only send: {senders.join(receivers, senders.from_key == receivers.to_key, 'left_anti').count():,}")
    n_acc = acc.count()
    in_file = keys.join(acc.select(F.col("key").alias("k")), "k", "left_semi").count()
    rep.log(f"accounts file: {n_acc:,} rows | transaction accounts found in it: {in_file:,} / {n_keys:,}")
    known = df.agg(F.mean(F.col("from_entity_id").isNotNull().cast("double")).alias("s"),
                   F.mean(F.col("to_entity_id").isNotNull().cast("double")).alias("r")).first()  # fmt: skip
    rep.log(f"transactions with sender entity known: {pct(known['s'])} | receiver: {pct(known['r'])}")
    per_entity = acc.groupBy("entity_id").count()
    pe = per_entity.agg(F.count(F.lit(1)).alias("n"), F.mean("count").alias("mean"), F.max("count").alias("max"),
                        F.mean((F.col("count") > 1).cast("double")).alias("multi")).first()  # fmt: skip
    rep.log(f"entities: {pe['n']:,} | accounts per entity: mean {pe['mean']:.2f}, max {pe['max']:,}, "
            f"share with > 1 account {pct(pe['multi'])}")
    same = df.agg(F.sum("same_entity").alias("n"),
                  F.mean(F.when(F.col("same_entity") == 1, F.col(TARGET))).alias("rate")).first()  # fmt: skip
    rep.log(f"same-entity transfers: {same['n']:,} ({pct(same['n'] / n_rows)}), laundering rate {pct(same['rate'])}")
    rep.log("laundering by SENDER entity type:")
    rep.log(fmt(sd.rate_table(df, "from_entity_type", n_rows, n_l)))

    # -------------------------------------------------------------------------------------------- 5. types
    rep.section("5. Payment formats, currencies, self-transfers")
    fmt_table = sd.rate_table(df, "payment_format", n_rows, n_l)
    rep.log(fmt(fmt_table))
    rep.log(fmt(sd.rate_table(df, "payment_currency", n_rows, n_l)))
    for col, label in (("cross_currency", "cross-currency"), ("self_transfer", "self-transfer"),
                       ("same_bank", "same bank")):  # fmt: skip
        r = df.groupBy(col).agg(F.count(F.lit(1)).alias("n"), F.mean(TARGET).alias("rate")).collect()
        d = {int(x[col]): (x["n"], x["rate"]) for x in r}
        rep.log(f"{label}: {d.get(1, (0, 0))[0]:,} rows, laundering rate {pct(d.get(1, (0, 0))[1] or 0)} "
                f"vs {pct(d.get(0, (0, 0))[1] or 0)} otherwise")
    rep.log("payment formats of self-transfers / reinvestment by day:")
    rep.log(fmt(sd.rate_table(df.filter(F.col("self_transfer") == 1), "payment_format", n_rows, n_l)))
    rein = df.filter(F.col("payment_format") == "Reinvestment").groupBy("day").count().orderBy("day").collect()
    rep.log(f"Reinvestment per day: {[(r['day'], r['count']) for r in rein]}")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ft = fmt_table.sort_values("laundering_rate_%")
    ax.barh([str(i) for i in ft.index], ft["laundering_rate_%"], color="#DD8452")
    ax.set_xlabel("Laundering rate (%)")
    ax.set_title("HI-Medium: laundering rate by payment format")
    fig.tight_layout()
    fig.savefig(repo_path(FIG_DIR) / "p2b_01m_payment_format.png", dpi=130)
    plt.close(fig)

    # -------------------------------------------------------------------------------------------- 6. USD
    rep.section("6-7. Exchange rates and amounts in USD (sections 6 and 7 of the Small report)")
    rep.log(fmt(rates))
    cross = df.filter(F.col("cross_currency") == 1)
    rate_map = F.create_map(*[x for cur, r in rates["usd_per_unit"].items() for x in (F.lit(cur), F.lit(float(r)))])
    gap = cross.withColumn("gap", F.abs(F.col("amount_received") * rate_map[F.col("receiving_currency")]
                                        / F.col("amount_usd") - 1))  # fmt: skip
    q = gap.agg(F.percentile_approx("gap", [0.5, 0.99], 100000).alias("q"), F.max("gap").alias("mx")).first()
    rep.log(f"check on cross-currency rows: |received in USD / paid in USD - 1| median {q['q'][0]:.2e}, "
            f"p99 {q['q'][1]:.2e}, max {q['mx']:.2e}")
    qs = [0.01, 0.25, 0.5, 0.75, 0.99]
    for lab, v in (("legitimate", 0), ("laundering", 1)):
        qq = df.filter(F.col(TARGET) == v).agg(F.percentile_approx("amount_usd", qs, 100000)).first()[0]
        rep.log(f"amount_usd quantiles {qs} {lab:>10}: {[round(x, 2) for x in qq]}")
    rep.log(fmt(sd.implied_rates(df).head(15)))

    # -------------------------------------------------------------------------------------------- 8. patterns
    rep.section("8. Laundering patterns")
    att = pat_pd.groupby("attempt_id").agg(pattern_type=("pattern_type", "first"), n_tx=("timestamp", "size"),
                                           start=("timestamp", "min"), end=("timestamp", "max"))  # fmt: skip
    att["duration_h"] = (att["end"] - att["start"]) / pd.Timedelta(hours=1)
    per_type = att.groupby("pattern_type").agg(
        attempts=("n_tx", "size"), tx=("n_tx", "sum"), duration_h_median=("duration_h", "median"),
        duration_h_p90=("duration_h", lambda s: s.quantile(0.9)), duration_h_max=("duration_h", "max"),
    ).sort_values("tx", ascending=False)  # fmt: skip
    rep.log(fmt(per_type))
    rep.log(f"attempt duration: median {att['duration_h'].median():.1f} h, p90 {att['duration_h'].quantile(0.9):.1f} h,"
            f" max {att['duration_h'].max():.1f} h")
    cov = df.filter(F.col(TARGET) == 1).agg(F.mean((F.col("attempt_id") >= 0).cast("double"))).first()[0]
    rep.log(f"laundering transactions inside a documented attempt: {pct(cov)}")
    bad = df.filter((F.col("attempt_id") >= 0) & (F.col(TARGET) == 0)).count()
    rep.log(f"matched pattern transactions labelled legitimate: {bad:,}")
    rep.log(fmt(sd.rate_table(df.filter(F.col(TARGET) == 1).fillna({"pattern_type": "<none>"}), "pattern_type",
                              n_rows, n_l)[["laundering", "share_of_laundering_%"]]))  # fmt: skip

    fig, ax = plt.subplots(figsize=(7, 3.6))
    pt = per_type.sort_values("tx")
    ax.barh(pt.index.astype(str), pt["tx"], color="#4C72B0")
    ax.set_title("HI-Medium: documented laundering attempts by pattern")
    ax.set_xlabel("Transactions")
    fig.tight_layout()
    fig.savefig(repo_path(FIG_DIR) / "p2b_01m_patterns.png", dpi=130)
    plt.close(fig)

    # -------------------------------------------------------------------------------------------- 9. accounts
    rep.section("9. Accounts involved in laundering")
    lf = df.filter(F.col(TARGET) == 1).select("from_key").distinct()
    lt = df.filter(F.col(TARGET) == 1).select("to_key").distinct()
    rep.log(f"accounts sending laundering: {lf.count():,} | receiving: {lt.count():,}")
    share = (df.join(lf, "from_key", "left_semi").groupBy("from_key").agg(F.mean(TARGET).alias("s"))
             .agg(F.percentile_approx("s", 0.5, 10000).alias("med"), F.mean("s").alias("mean")).first())  # fmt: skip
    rep.log(f"for accounts that send laundering, share of their outgoing transactions that are laundering: "
            f"median {pct(share['med'])}, mean {pct(share['mean'])}")
    first_l = df.filter(F.col(TARGET) == 1).groupBy("from_key").agg(F.min("timestamp").alias("first_l"))
    after = df.join(first_l, "from_key").filter(F.col("timestamp") > F.col("first_l"))
    a = after.agg(F.count(F.lit(1)).alias("n"), F.mean(TARGET).alias("rate")).first()
    rep.log(f"their outgoing transactions AFTER their first laundering: {a['n']:,}, of which laundering "
            f"{pct(a['rate'])} (base {pct(n_l / n_rows)})")
    for name, key, other, lset in (("out-degree", "from_key", "to_key", lf), ("in-degree", "to_key", "from_key", lt)):
        deg = df.groupBy(key).agg(F.countDistinct(other).alias("deg"))
        flag = lset.withColumnRenamed(lset.columns[0], key).withColumn("laundering_account", F.lit(1))
        r = (deg.join(flag, key, "left").fillna({"laundering_account": 0}).groupBy("laundering_account")
             .agg(F.percentile_approx("deg", [0.5, 0.9], 10000).alias("q")).collect())  # fmt: skip
        rep.log(f"{name}: " + ", ".join(f"{'laundering' if x['laundering_account'] else 'other'} accounts median "
                                         f"{x['q'][0]} / p90 {x['q'][1]}" for x in r))

    # -------------------------------------------------------------------------------------------- 10. money tracking
    # NEW. If the label followed accounts ("everything leaving a dirty account is dirty"), the outflows of accounts that
    # received laundering would be laundering at a high rate after the first dirty inflow. If it follows AMOUNTS, an
    # account's laundering outflows should be close to (at most about) its laundering inflows.
    rep.section("10. NEW: does the label follow the money or the account?")
    lin = df.filter(F.col(TARGET) == 1).groupBy(F.col("to_key").alias("k")).agg(
        F.sum("amount_usd").alias("in_usd"), F.min("timestamp").alias("first_in"))
    lout = df.filter(F.col(TARGET) == 1).groupBy(F.col("from_key").alias("k")).agg(F.sum("amount_usd").alias("out_usd"))
    both = lin.join(lout, "k", "full")
    cats = both.agg(
        F.sum((F.col("in_usd").isNotNull() & F.col("out_usd").isNull()).cast("int")).alias("only_receive"),
        F.sum((F.col("in_usd").isNull() & F.col("out_usd").isNotNull()).cast("int")).alias("only_send"),
        F.sum((F.col("in_usd").isNotNull() & F.col("out_usd").isNotNull()).cast("int")).alias("both"),
    ).first()
    rep.log(f"accounts with laundering: only receive {cats['only_receive']:,} | only send {cats['only_send']:,} | "
            f"both {cats['both']:,}")
    ratio = both.filter(F.col("in_usd").isNotNull() & F.col("out_usd").isNotNull()).withColumn(
        "r", F.col("out_usd") / F.col("in_usd"))
    rq = ratio.agg(F.percentile_approx("r", [0.1, 0.25, 0.5, 0.75, 0.9], 10000).alias("q"),
                   F.mean((F.abs(F.col("r") - 1) <= 0.1).cast("double")).alias("close")).first()  # fmt: skip
    rep.log(f"for accounts doing both: laundering out / laundering in (USD), quantiles 10/25/50/75/90 %: "
            f"{[round(x, 3) for x in rq['q']]} | share within +/-10 %: {pct(rq['close'])}")
    outflows = df.join(lin.select(F.col("k").alias("from_key"), "first_in"), "from_key").filter(
        F.col("timestamp") >= F.col("first_in"))
    o = outflows.agg(F.count(F.lit(1)).alias("n"), F.mean(TARGET).alias("rate")).first()
    rep.log(f"outgoing transactions of accounts AFTER their first laundering inflow: {o['n']:,}, laundering "
            f"{pct(o['rate'])} (if the label followed the account, this would be close to 100 %)")

    # -------------------------------------------------------------------------------------------- 11. tail
    rep.section("11. NEW: candidate end-of-simulation tail (as found on Small)")
    med = by_day["laundering_rate_%"].median()
    tail = by_day[by_day["laundering_rate_%"] > 10 * med]
    rep.log(f"median daily laundering rate {med:.3f} %; days above 10 x the median: "
            f"{list(tail.index)} ({int(tail['rows'].sum()):,} rows, {int(tail['laundering'].sum()):,} laundering)")

    rep.section("12. Output")
    rep.log(f"columns: {df.columns}")
    rep.log("label-derived columns (never model inputs): is_laundering, attempt_id, pattern_type, pattern_detail")
    rep.log(f"run time: {time.time() - t0:,.0f} s")
    rep.save()
    spark.stop()


if __name__ == "__main__":
    main()
