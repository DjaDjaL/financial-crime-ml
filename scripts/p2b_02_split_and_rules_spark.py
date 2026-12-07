"""Project 2B, step 2 on HI-Medium with PySpark: the frozen split, typology rules v2, first reference scores.

Run from the repository root (after step 1 on HI-Medium):
    uv run python scripts/p2b_02_split_and_rules_spark.py
Reads:   data/interim/medium/aml_clean.parquet and aml_patterns.parquet (step 1),
         configs/split_aml_medium.yaml, configs/rules_medium.yaml, configs/spark.yaml
Writes:  data/interim/medium/aml_step2_base.parquet    main-period rows + tx_id + block (checkpoint, see section 1)
         data/interim/medium/aml_rules.parquet         tx_id + rule features (checkpoint, see section 3)
         data/interim/medium/aml_scored_eval.parquet   validation and test rows with flags and score (for pandas)
         reports/p2b_02_split_and_rules_medium.txt     everything printed below
         reports/figures/p2b_02m_*.png                 two figures (not versioned)

Sections:
 1. Main period (days 0-15) + a transaction id; the tail (days 16-27) is set aside.
 2. The frozen split (burn-in / train / valid / test): size, laundering, and spill-over of attempts per block;
    where IBM's 60 / 20 / 20 by transaction count would fall.
 3. Rule features with Spark windows (past only), on all main-period rows.
 4. Thresholds learned on TRAIN without labels: v1 (HI-Small rule) against 2a (per account) and 2b (relative).
 5. TRAIN diagnostics: what each rule and each fan variant catches; the success criteria of configs/rules_medium.yaml
    decide which rules enter the score (written before the run).
 6. The score on validation and test: ranking metrics, F1 (alert rate chosen on validation), bootstrap interval.
 7. Test results by segment (attempt started before the test block or not; sender seen before or not) and by pattern.
 8. Output.

How Spark and pandas share the work: Spark computes everything on the 32 million rows and writes parquet; pandas
reads only the validation and test columns it needs (about 11 million rows x 8 columns) for the metrics of
`fincrime.common.metrics`, which need sorted arrays (sklearn), exactly as on HI-Small.
"""

from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from fincrime.aml import spark_rules as sr  # noqa: E402
from fincrime.aml.data import TARGET  # noqa: E402
from fincrime.aml.rules import RULES  # noqa: E402
from fincrime.common.config import load_yaml, repo_path  # noqa: E402
from fincrime.common.metrics import best_rate_by_f1, f1_at_alert_rate, ranking_metrics  # noqa: E402
from fincrime.common.report import TextReport  # noqa: E402
from fincrime.common.spark import get_spark  # noqa: E402
from fincrime.common.stats import cluster_bootstrap  # noqa: E402

FIG_DIR = "reports/figures"
ALERT_RATES = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02)  # shares of transactions flagged, for the F1 choice
N_BOOT = 100  # bootstrap resamples (each one recomputes the PR-AUC on ~7 million test rows)
IBM_HI_MEDIUM = (
    "IBM paper, HI-Medium (their split): GIN 42.3 %, PNA 59.7 %, GFP + LightGBM 59.5 %, GFP + XGBoost 65.7 %"
)


def pct(x: float) -> str:
    return f"{100 * x:.3f} %"


def fmt(t: pd.DataFrame) -> str:
    return t.to_string(float_format=lambda v: f"{v:,.4f}")


def rows_to_frame(rows: list, index: str | None = None) -> pd.DataFrame:
    t = pd.DataFrame([r.asDict() for r in rows])
    return t.set_index(index) if index else t


def main() -> None:
    from pyspark.sql import functions as F

    rep = TextReport("p2b_02_split_and_rules_medium")
    t0 = time.time()
    paths = load_yaml("configs/paths.yaml")["ibm_aml_medium"]
    interim = repo_path(paths["interim"])
    repo_path(FIG_DIR).mkdir(parents=True, exist_ok=True)
    blocks = sr.check_split(load_yaml("configs/split_aml_medium.yaml"))
    cfg = sr.RuleConfigV2.from_dict(load_yaml("configs/rules_medium.yaml"))
    first_test_day = dict((n, a) for n, a, _ in blocks)["test"]
    last_day = blocks[-1][2]

    spark = get_spark("p2b_02_split_and_rules_medium")
    conf = spark.sparkContext.getConf()
    rep.section("0. Spark session")
    rep.log(
        f"Spark {spark.version} | master {conf.get('spark.master')} | driver memory "
        f"{conf.get('spark.driver.memory')} (capped for this computer by common/spark.size_for_machine)"
    )

    # -------------------------------------------------------------------------------------------- 1. main period
    rep.section("1. Main period and transaction id")
    clean = spark.read.parquet(str(interim / "aml_clean.parquet"))
    tail = clean.filter(F.col("day") > last_day).agg(F.count(F.lit(1)).alias("n"), F.sum(TARGET).alias("l")).first()
    rep.log(f"tail (days > {last_day}) set aside: {tail['n']:,} rows, {tail['l']:,} laundering")
    # tx_id: monotonically_increasing_id() is unique but NOT reproducible if Spark recomputes the plan (it depends on
    # the partitioning). Writing the table once and reading it back freezes the ids: every later join on tx_id
    # (features, flags) refers to the same rows. Same "checkpoint in parquet" idea as step 1 (document, part I3).
    base_path = interim / "aml_step2_base.parquet"
    (
        clean.filter(F.col("day") <= last_day)
        .withColumn("tx_id", F.monotonically_increasing_id())
        .withColumn("block", sr.block_column(F.col("day"), blocks))
        .write.mode("overwrite")
        .partitionBy("block")
        .parquet(str(base_path))
    )
    df = spark.read.parquet(str(base_path))
    n_main = df.count()
    rep.log(f"main period (days 0-{last_day}): {n_main:,} rows written to {base_path.name} with tx_id and block")

    # -------------------------------------------------------------------------------------------- 2. split
    rep.section("2. The frozen split (configs/split_aml_medium.yaml)")
    pat = pd.read_parquet(interim / "aml_patterns.parquet", columns=["attempt_id", "timestamp"])
    first_date = pd.Timestamp(df.agg(F.min("timestamp")).first()[0]).normalize()
    start_day = ((pat.groupby("attempt_id")["timestamp"].min() - first_date) // pd.Timedelta(days=1)).astype(int)
    starts = spark.createDataFrame([(int(a), int(d)) for a, d in start_day.items()], "attempt_id int, start_day int")
    block_first = {n: a for n, a, _ in blocks}
    first_day_of_block = F.create_map(*[x for n, a in block_first.items() for x in (F.lit(n), F.lit(a))])
    flagged = df.join(F.broadcast(starts), "attempt_id", "left").withColumn(
        "started_before", (F.col("start_day") < F.try_element_at(first_day_of_block, F.col("block"))).cast("int")
    )
    summary = rows_to_frame(flagged.groupBy("block").agg(
        F.min("day").alias("first_day"), F.max("day").alias("last_day"), F.count(F.lit(1)).alias("rows"),
        F.sum(TARGET).alias("laundering"),
        F.sum(F.when(F.col("attempt_id") >= 0, 1).otherwise(0)).alias("in_documented_attempt"),
        F.sum(F.when(F.col("attempt_id") >= 0, F.col("started_before")).otherwise(0)).alias("started_before"),
    ).collect(), "block").loc[[n for n, _, _ in blocks]]  # fmt: skip
    summary["share_rows_%"] = 100 * summary["rows"] / n_main
    summary["rate_%"] = 100 * summary["laundering"] / summary["rows"]
    summary["attempt_started_before_block_%"] = 100 * summary["started_before"] / summary["in_documented_attempt"]
    rep.log(fmt(summary.drop(columns="started_before")))
    by_day = rows_to_frame(df.groupBy("day").count().orderBy("day").collect(), "day")["count"]
    cum = by_day.cumsum() / by_day.sum()
    rep.log(
        f"IBM-like 60 / 20 / 20 by transaction count (main period): 60 % reached on day "
        f"{int((cum >= 0.6).idxmax())}, 80 % on day {int((cum >= 0.8).idxmax())} "
        f"(our blocks: train ends day {blocks[1][2]}, valid day {blocks[2][2]})"
    )

    # -------------------------------------------------------------------------------------------- 3. features
    rep.section("3. Rule features (Spark windows, past only)")
    t1 = time.time()
    feats_path = interim / "aml_rules.parquet"
    sr.rule_features(df, cfg).write.mode("overwrite").parquet(str(feats_path))
    feats = spark.read.parquet(str(feats_path))
    rep.log(
        f"features for {feats.count():,} transactions in {time.time() - t1:,.0f} s (history: all main-period rows,"
        f" burn-in included) -> {feats_path.name}"
    )
    full = df.select("tx_id", "block", "day", "from_key", "to_key", "amount_usd", TARGET, "attempt_id", "pattern_type",
                     "from_entity_id").join(feats, "tx_id")  # fmt: skip
    train = full.filter(F.col("block") == "train").cache()  # several aggregations below: cached (part I3)
    qs = [0.5, 0.9, 0.99, 0.999]
    cols = ("out_new_receivers", "in_new_senders", "out_new_base", "received_usd", "struct_count", "reciprocal_count")
    q = train.agg(*[F.percentile_approx(c, qs, 10_000).alias(c) for c in cols]).first()
    rep.log(f"feature quantiles on train {qs}:")
    for c in cols:
        rep.log(f"  {c:>18}: {[round(float(v), 1) for v in q[c]]}")

    # -------------------------------------------------------------------------------------------- 4. thresholds
    rep.section("4. Fan thresholds learned on train (no label)")
    thr = sr.learn_thresholds(train, cfg)
    rep.log(
        f"v1 (quantile {cfg.base.quantile} over transactions, HI-Small rule): fan_out {thr['v1_fan_out']:.0f}, "
        f"fan_in {thr['v1_fan_in']:.0f}"
    )
    rep.log(
        f"2a (quantile {cfg.account_quantile} over accounts of their max): fan_out {thr['a_fan_out']:.0f}, "
        f"fan_in {thr['a_fan_in']:.0f}"
    )
    rep.log(
        f"2b: count >= {cfg.relative_factor:g} x (usual count for the window + 1), usual count measured over the "
        f"previous {cfg.baseline_hours} h; combined = 2a AND 2b; variant used in the score: {cfg.fan_mode}"
    )
    top = (train.groupBy("from_key").agg(F.count(F.lit(1)).alias("tx"), F.max("out_new_receivers").alias("max_new"))
           .orderBy(F.desc("max_new")).limit(5).collect())  # fmt: skip
    rep.log(
        "senders with the largest fan-out count on train (the hubs that set the v1 threshold): "
        + "; ".join(f"{r['from_key']} ({r['tx']:,} tx, max {r['max_new']:.0f} new receivers)" for r in top)
    )

    # -------------------------------------------------------------------------------------------- 5. train diagnostics
    rep.section("5. What each rule catches (TRAIN only) and which rules enter the score")
    scored_train = sr.add_flags(train, cfg, thr)
    variants = [f"{s}_{m}" for s in ("fan_out", "fan_in") for m in sr.FAN_MODES]
    rule_cols = [f"rule_{r}" for r in RULES]
    agg = scored_train.agg(
        F.count(F.lit(1)).alias("n"), F.sum(TARGET).alias("pos"),
        *[F.sum(c).alias(f"fired_{c}") for c in variants + rule_cols],
        *[F.sum(F.col(c) * F.col(TARGET)).alias(f"hit_{c}") for c in variants + rule_cols],
    ).first().asDict()  # fmt: skip
    base_rate = agg["pos"] / agg["n"]
    rows = []
    for c in variants + rule_cols:
        fired, hit = agg[f"fired_{c}"] or 0, agg[f"hit_{c}"] or 0
        rate = hit / fired if fired else float("nan")
        rows.append({"flag": c, "fires_%": 100 * fired / agg["n"], "laundering_rate_when_fired_%": 100 * rate,
                     "lift": rate / base_rate, "recall_%": 100 * hit / agg["pos"]})  # fmt: skip
    diag = pd.DataFrame(rows).set_index("flag")
    rep.log(fmt(diag))
    rep.log(f"train base rate: {pct(base_rate)} ({agg['pos']:,} laundering / {agg['n']:,} rows)")
    # success criteria (configs/rules_medium.yaml, written before the run)
    candidates = [r for r in RULES if diag.loc[f"rule_{r}", "lift"] >= cfg.min_lift_train]

    def caught_by_others(r: str):
        return sum((F.col(f"rule_{o}") for o in candidates if o != r), F.lit(0))

    only: dict = {}
    if candidates:  # laundering caught by the rule and by NO other candidate rule = what the rule adds
        only = scored_train.filter(F.col(TARGET) == 1).agg(*[
            F.sum(((F.col(f"rule_{r}") == 1) & (caught_by_others(r) == 0)).cast("long")).alias(r) for r in candidates
        ]).first().asDict()  # fmt: skip
    kept = [r for r in candidates if (only[r] or 0) / agg["pos"] >= cfg.min_added_recall_train]
    for r in RULES:
        added = (only.get(r) or 0) / agg["pos"] if r in candidates else float("nan")
        status = "KEPT" if r in kept else ("dropped: lift" if r not in candidates else "dropped: added recall")
        rep.log(
            f"  {r:>13}: lift {diag.loc[f'rule_{r}', 'lift']:.2f}, "
            f"added recall {pct(added) if added == added else 'n/a'} -> {status}"
        )
    rep.log(f"rules in the score: {kept}")
    n_by = rows_to_frame(scored_train.withColumn("n_rules", sum((F.col(f"rule_{r}") for r in kept), F.lit(0)))
                         .groupBy("n_rules").agg(F.count(F.lit(1)).alias("rows"), F.mean(TARGET).alias("rate"))
                         .orderBy("n_rules").collect(), "n_rules")  # fmt: skip
    n_by["rate"] *= 100
    rep.log("laundering rate (%) by number of kept rules fired (train):")
    rep.log(fmt(n_by))
    train.unpersist()

    # -------------------------------------------------------------------------------------------- 6. evaluation
    rep.section("6. Rule score on validation and test")
    max_amount = float(full.agg(F.max("amount_usd")).first()[0])
    # sender "seen before" = the sender had a transaction on an earlier day (label-free, for the segments)
    first_send = df.groupBy(F.col("from_key")).agg(F.min("day").alias("sender_first_day"))
    ev = (
        full.filter(F.col("block").isin("valid", "test"))
        .join(first_send, "from_key", "left")
        .join(F.broadcast(starts), "attempt_id", "left")
    )
    ev = sr.rule_score(sr.add_flags(ev, cfg, thr), kept, max_amount)
    ev_path = interim / "aml_scored_eval.parquet"
    ev.select(
        "block", "day", TARGET, "rule_score", "attempt_id", "pattern_type", "from_entity_id",
        (F.col("sender_first_day") < F.col("day")).cast("int").alias("sender_seen_before"),
        (F.coalesce(F.col("start_day"), F.lit(999)) < F.try_element_at(first_day_of_block, F.col("block"))).cast("int")
        .alias("attempt_started_before"), *rule_cols,
    ).write.mode("overwrite").partitionBy("block").parquet(str(ev_path))  # fmt: skip
    rep.log(f"validation + test rows scored and written to {ev_path.name}; metrics in pandas below")

    results = {}
    for blk in ("valid", "test"):
        p = pd.read_parquet(ev_path / f"block={blk}")
        y, s = p[TARGET].to_numpy(dtype=np.int8), p["rule_score"].to_numpy()
        res = ranking_metrics(y, s, rate=0.01)
        for r in (0.001, 0.005):
            k = max(1, int(np.floor(r * len(y))))
            topk = np.argsort(-s, kind="stable")[:k]
            res[f"recall@{r:.1%}"], res[f"precision@{r:.1%}"] = y[topk].sum() / y.sum(), y[topk].mean()
        results[blk] = (p, y, s)
        rep.log(f"{blk}: " + ", ".join(f"{k}={v:.4f}" for k, v in res.items()))
    rate_star, f1_valid = best_rate_by_f1(results["valid"][1], results["valid"][2], ALERT_RATES)
    p_te, y_te, s_te = results["test"]
    f1_test = f1_at_alert_rate(y_te, s_te, rate_star)
    rep.log(
        f"F1 (laundering class): alert rate chosen on validation = {rate_star:.2%} (valid F1 {f1_valid:.4f}); "
        f"test F1 at that rate = {f1_test:.4f}"
    )
    rep.log(IBM_HI_MEDIUM)
    groups = p_te["from_entity_id"].astype("string").fillna("NA").to_numpy()
    boot = cluster_bootstrap(groups, lambda idx: float(average_precision_score(y_te[idx], s_te[idx])), n_boot=N_BOOT)
    rep.log(
        f"test PR-AUC {average_precision_score(y_te, s_te):.4f}, 95 % interval by sender entity "
        f"[{np.quantile(boot, 0.025):.4f}, {np.quantile(boot, 0.975):.4f}] ({N_BOOT} resamples)"
    )

    # -------------------------------------------------------------------------------------------- 7. segments
    rep.section("7. Test results by segment and by laundering pattern")
    for r in (0.005, rate_star):
        k = max(1, int(np.floor(r * len(p_te))))
        flag = np.zeros(len(p_te), dtype=bool)
        flag[np.argsort(-s_te, kind="stable")[:k]] = True
        p_te[f"flagged_{r:.2%}"] = flag
    lab = p_te[p_te[TARGET] == 1].copy()
    rate_cols = [f"flagged_{r:.2%}" for r in (0.005, rate_star)]
    lab["attempt"] = np.select(
        [lab["attempt_id"] < 0, lab["attempt_started_before"] == 1],
        ["no documented attempt", "attempt started before test"],
        "attempt started in test",
    )
    for seg in ("attempt", "sender_seen_before"):
        t = lab.groupby(seg).agg(laundering=(TARGET, "size"), **{f"recall@{c[8:]}": (c, "mean") for c in rate_cols})
        rep.log(f"test recall by {seg}:")
        rep.log(fmt(t))
    lab["pattern"] = lab["pattern_type"].astype("string").fillna("<no documented pattern>")
    tab = lab.groupby("pattern").agg(laundering=(TARGET, "size"), **{f"recall@{c[8:]}": (c, "mean") for c in rate_cols})
    tab = tab.sort_values("laundering", ascending=False)
    rep.log("test recall by pattern:")
    rep.log(fmt(tab))
    rep.log(
        "share of test laundering where each rule fires: "
        + ", ".join(f"{r} {pct(lab[f'rule_{r}'].mean())}" for r in RULES)
    )

    fig, ax = plt.subplots(figsize=(8, 3.8))
    col = f"recall@{0.005:.2%}"
    tb = tab.sort_values(col)
    ax.barh(tb.index, 100 * tb[col], color="#4C72B0")
    for yv, (rv, n) in enumerate(zip(100 * tb[col], tb["laundering"], strict=True)):
        ax.text(rv, yv, f"  {rv:.1f} % of {n:,}", va="center", fontsize=8)
    ax.set_xlim(0, max(10, 100 * tb[col].max() * 1.45))
    ax.set_xlabel("Recall on test when 0.5 % of transactions are flagged (%)")
    ax.set_title("HI-Medium, typology rules v2: test recall by laundering pattern")
    fig.tight_layout()
    fig.savefig(repo_path(FIG_DIR) / "p2b_02m_rules_by_pattern.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    fan = diag.loc[variants]
    ax.barh(fan.index, fan["lift"], color=["#8C8C8C", "#4C72B0", "#DD8452", "#55A868"] * 2)
    for yv, (lv, fr) in enumerate(zip(fan["lift"], fan["fires_%"], strict=True)):
        ax.text(lv if lv == lv else 0, yv, f"  lift {lv:.1f}, fires {fr:.3f} %", va="center", fontsize=8)
    ax.set_xlabel("Lift on train (laundering rate when fired / base rate)")
    ax.set_title("Fan-out / fan-in: v1 (HI-Small) vs per-account (2a), relative (2b), combined")
    fig.tight_layout()
    fig.savefig(repo_path(FIG_DIR) / "p2b_02m_fan_variants.png", dpi=130)
    plt.close(fig)

    # -------------------------------------------------------------------------------------------- 8. output
    rep.section("8. Output")
    rep.log(f"first test day: {first_test_day}; thresholds: {thr}; kept rules: {kept}")
    rep.log(f"run time: {time.time() - t0:,.0f} s")
    rep.save()
    spark.stop()


if __name__ == "__main__":
    main()
