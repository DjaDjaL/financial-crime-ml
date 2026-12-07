"""Project 2B, step 4 on HI-Medium: two-hop upstream graph features, XGBoost challenger, and IBM's own split.

Run from the repository root (after step 3; long: run it overnight, the computer must not go to sleep):
    uv run python scripts/p2b_04_graph_features_spark.py
Reads:   data/interim/medium/aml_clean.parquet, aml_patterns.parquet (step 1); configs/*.yaml
Writes:  data/interim/medium/aml_all_*.parquet   all 28 days (tail included), checkpoints of each feature family
         data/interim/medium/aml_features_all.parquet   one table, partitioned by our block AND IBM's block
         data/interim/medium/models/p2b_04_models.joblib
         reports/p2b_04_graph_features_medium.txt, reports/figures/p2b_04m_*.png

Why all 28 days: IBM's split (60 / 20 / 20 by transaction count, in time order) puts the end-of-simulation tail into
its test set. To compare with their published F1 on THEIR terms, every row needs features, tail included. Adding the
tail changes nothing for days 0-15: every feature looks at the past only. So the features are rebuilt once on all
days, and both splits read the same table.

Sections:
 1. All days + a new tx_id + two split labels: ours (burn-in / train / valid / test / tail) and IBM's.
 2. Rule features (step 2), behaviour features (step 3), two-hop upstream graph features (NEW), each written once.
 3. One feature table; samples (all laundering + 5 % of the rest) for each split.
 4. Our split: LightGBM with step-3 features (reference) vs + graph features; + graph without artefacts; XGBoost.
 5. Our split, best model on validation: does the graph help the laundering WITHOUT a documented pattern?
 6. IBM's split: the best families retrained and tested on their terms, next to their published F1.
 7. Output.
"""

from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import joblib  # noqa: E402
import lightgbm as lgb  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from fincrime.aml import model_features as mf  # noqa: E402
from fincrime.aml import spark_features as sf  # noqa: E402
from fincrime.aml import spark_graph as sg  # noqa: E402
from fincrime.aml import spark_rules as sr  # noqa: E402
from fincrime.aml.data import TARGET  # noqa: E402
from fincrime.common.config import load_yaml, repo_path  # noqa: E402
from fincrime.common.metrics import (  # noqa: E402
    best_rate_by_f1,
    f1_at_alert_rate,
    precision_at_alert_rate,
    recall_at_alert_rate,
)
from fincrime.common.report import TextReport  # noqa: E402
from fincrime.common.spark import get_spark  # noqa: E402
from fincrime.common.stats import cluster_bootstrap  # noqa: E402

try:  # XGBoost is optional: `uv pip install "xgboost>=2.0"`; skipped with a message if missing
    import xgboost as xgb
except ImportError:  # pragma: no cover
    xgb = None

FIG_DIR = "reports/figures"
ALERT_RATES = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02)
N_BOOT = 100
IBM_HI_MEDIUM = {"GIN": 42.3, "PNA": 59.7, "GFP + LightGBM": 59.5, "GFP + XGBoost": 65.7}  # F1 %, their split
EVAL_COLS = [TARGET, "attempt_id", "pattern_type", "from_entity_id", "sender_laundered_in_train",
             "attempt_started_before"]  # fmt: skip


def fmt(t: pd.DataFrame) -> str:
    return t.to_string(float_format=lambda v: f"{v:,.4f}")


def top_k_mask(score: np.ndarray, rate: float) -> np.ndarray:
    k = max(1, int(np.floor(rate * len(score))))
    mask = np.zeros(len(score), dtype=bool)
    mask[np.argsort(-score, kind="stable")[:k]] = True
    return mask


def main() -> None:
    from pyspark.sql import functions as F

    rep = TextReport("p2b_04_graph_features_medium")
    t0 = time.time()
    interim = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"])
    (interim / "models").mkdir(parents=True, exist_ok=True)
    repo_path(FIG_DIR).mkdir(parents=True, exist_ok=True)
    blocks = sr.check_split(load_yaml("configs/split_aml_medium.yaml"))
    rcfg = sr.RuleConfigV2.from_dict(load_yaml("configs/rules_medium.yaml"))
    mcfg = load_yaml("configs/model_aml.yaml")
    sets = {"lgbm_step3": mf.FULL, "lgbm_graph": mf.FULL_GRAPH, "lgbm_graph_no_artefacts": mf.NO_ARTEFACTS_GRAPH,
            "xgb_graph": mf.FULL_GRAPH}  # fmt: skip
    for feats in sets.values():
        mf.check_no_leak(feats)
    if xgb is None:
        sets.pop("xgb_graph")

    spark = get_spark("p2b_04_graph_features_medium")
    conf = spark.sparkContext.getConf()
    rep.section("0. Spark session")
    rep.log(
        f"Spark {spark.version} | master {conf.get('spark.master')} | driver memory {conf.get('spark.driver.memory')}"
        f" | XGBoost {'available' if xgb is not None else 'NOT installed: skipped (uv pip install xgboost)'}"
    )

    # -------------------------------------------------------------------------------------------- 1. all days
    rep.section("1. All 28 days, new tx_id, our split and IBM's split")
    clean = spark.read.parquet(str(interim / "aml_clean.parquet"))
    t_sec = sr.seconds_column()
    cuts = clean.select(t_sec.alias("t")).agg(F.percentile_approx("t", [0.6, 0.8], 100_000)).first()[0]
    base_path = interim / "aml_all_base.parquet"
    (
        clean.withColumn("tx_id", F.monotonically_increasing_id())
        .withColumn("block", F.when(F.col("day") > blocks[-1][2], F.lit("tail"))
                    .otherwise(sr.block_column(F.col("day"), blocks)))
        .withColumn("ibm_block", F.when(t_sec < cuts[0], F.lit("train"))
                    .when(t_sec < cuts[1], F.lit("valid")).otherwise(F.lit("test")))
        .write.mode("overwrite").parquet(str(base_path))
    )  # fmt: skip
    base = spark.read.parquet(str(base_path))  # tx_id frozen (step-2 document, C1)
    tab = pd.DataFrame([r.asDict() for r in base.groupBy("block", "ibm_block").agg(
        F.count(F.lit(1)).alias("rows"), F.sum(TARGET).alias("laundering"), F.min("day").alias("first_day"),
        F.max("day").alias("last_day")).orderBy("first_day", "ibm_block").collect()])  # fmt: skip
    rep.log("rows by our block x IBM block (IBM: 60 / 20 / 20 by transaction count, time order, tail included):")
    rep.log(tab.to_string(index=False))
    ibm = base.groupBy("ibm_block").agg(F.count(F.lit(1)).alias("rows"), F.mean(TARGET).alias("rate")).collect()
    rep.log("IBM blocks: " + "; ".join(f"{r['ibm_block']} {r['rows']:,} rows, laundering {100 * r['rate']:.3f} %"
                                       for r in sorted(ibm, key=lambda r: r["ibm_block"])))  # fmt: skip

    # -------------------------------------------------------------------------------------------- 2. features
    rep.section("2. Feature families on all days (each written once)")
    t1 = time.time()
    rules_path = interim / "aml_all_rules.parquet"
    sr.rule_features(base, rcfg).write.mode("overwrite").parquet(str(rules_path))
    rules = spark.read.parquet(str(rules_path))
    rep.log(f"rule features: {time.time() - t1:,.0f} s")
    t1 = time.time()
    beh_path = interim / "aml_all_behaviour.parquet"
    inp = base.select("tx_id", "timestamp", "from_key", "to_key", "amount_usd", "self_transfer").join(
        rules.select("tx_id", "new_pair"), "tx_id")  # fmt: skip
    sf.behaviour_features(inp).write.mode("overwrite").parquet(str(beh_path))
    beh = spark.read.parquet(str(beh_path))
    rep.log(f"behaviour features: {time.time() - t1:,.0f} s")
    t1 = time.time()
    graph_path = interim / "aml_all_graph.parquet"
    ginp = sg.upstream_flags(
        base.select("tx_id", "timestamp", "from_key", "to_key", "amount_usd", "self_transfer")
        .join(rules.select("tx_id", "new_pair", "received_usd", "sent_usd"), "tx_id")
        .join(beh.select("tx_id", "s_in_new_72h", "s_age_secs"), "tx_id")
    )  # fmt: skip
    flag_rates = ginp.agg(*[F.mean(c).alias(c) for c in ("u_new", "u_collector", "u_young", "u_forward")]).first()
    rep.log("upstream flags, share of all transactions: "
            + ", ".join(f"{k} {100 * v:.2f} %" for k, v in flag_rates.asDict().items()))  # fmt: skip
    sg.graph_features(ginp).write.mode("overwrite").parquet(str(graph_path))
    graph = spark.read.parquet(str(graph_path))
    rep.log(f"two-hop upstream graph features: {time.time() - t1:,.0f} s")

    # -------------------------------------------------------------------------------------------- 3. table + samples
    rep.section("3. One feature table, and samples for pandas")
    full = base.join(rules, "tx_id").join(beh, "tx_id").join(graph, "tx_id")
    thr = sr.learn_thresholds(full.filter(F.col("block") == "train"), rcfg)
    rep.log(f"rule thresholds learned on our train: {thr}")
    launderers = (
        full.filter((F.col("block") == "train") & (F.col(TARGET) == 1))
        .select(F.col("from_key").alias("k"))
        .distinct()
        .withColumn("sender_laundered_in_train", F.lit(1))
    )
    pat = pd.read_parquet(interim / "aml_patterns.parquet", columns=["attempt_id", "timestamp"])
    first_date = pd.Timestamp(full.agg(F.min("timestamp")).first()[0]).normalize()
    start_day = ((pat.groupby("attempt_id")["timestamp"].min() - first_date) // pd.Timedelta(days=1)).astype(int)
    starts = spark.createDataFrame([(int(a), int(d)) for a, d in start_day.items()], "attempt_id int, start_day int")
    first_of = F.create_map(*[x for n, a, _ in blocks for x in (F.lit(n), F.lit(a))])
    table = (
        sr.add_flags(full, rcfg, thr)
        .join(F.broadcast(launderers), F.col("from_key") == F.col("k"), "left").drop("k")
        .join(F.broadcast(starts), "attempt_id", "left")
        .withColumn("sender_laundered_in_train", F.coalesce("sender_laundered_in_train", F.lit(0)))
        .withColumn("attempt_started_before",
                    (F.coalesce("start_day", F.lit(999)) < F.try_element_at(first_of, F.col("block"))).cast("int"))
        .withColumn("log_amount_usd", F.log1p("amount_usd"))
        .withColumn("weekday", ((F.col("day") + 3) % 7).cast("int"))
        .withColumn("pass_ratio", F.expr("try_divide(sent_usd, received_usd)"))
    )  # fmt: skip
    for name, expr in sg.share_columns().items():
        table = table.withColumn(name, expr)
    keep = sorted(set(mf.FULL_GRAPH) | set(EVAL_COLS) | {"block", "ibm_block"})
    feat_path = interim / "aml_features_all.parquet"
    table.select(*keep).write.mode("overwrite").partitionBy("block", "ibm_block").parquet(str(feat_path))
    feats = spark.read.parquet(str(feat_path))
    show = ["up_recv_usd_72h", "up_new_share_72h", "up_collector_share_72h", "up_forward_share_72h",
            "r_up_new_usd_72h", "r_up_forward_usd_72h"]  # fmt: skip
    med = feats.filter(F.col("block") == "train").groupBy(TARGET).agg(
        *[F.percentile_approx(c, 0.5, 10_000).alias(c) for c in show],
        *[F.mean((F.col(c) > 0).cast("double")).alias(f"{c}>0")
          for c in ("up_collector_usd_72h", "up_forward_usd_72h")],
    ).collect()  # fmt: skip
    rep.log("graph features on our train, legitimate (0) vs laundering (1): medians, and share > 0:")
    rep.log(fmt(pd.DataFrame([r.asDict() for r in med]).set_index(TARGET).T))

    seed, rate = mcfg["seed"], mcfg["neg_sample_rate"]
    cols = sorted(set(mf.FULL_GRAPH) | {TARGET})
    samples = {}
    for split_col, blk in (("block", "train"), ("block", "valid"), ("ibm_block", "train"), ("ibm_block", "valid")):
        path = interim / f"aml_sample_{split_col}_{blk}.parquet"
        (feats.filter((F.col(split_col) == blk) & ((F.col(TARGET) == 1) | (F.rand(seed) < rate)))
         .select(*cols).write.mode("overwrite").parquet(str(path)))  # fmt: skip
        samples[(split_col, blk)] = pd.read_parquet(path)
        s = samples[(split_col, blk)]
        rep.log(f"sample {split_col}={blk}: {len(s):,} rows, {int(s[TARGET].sum()):,} laundering")

    # -------------------------------------------------------------------------------------------- 4. models
    def fit(name: str, tr: pd.DataFrame, va: pd.DataFrame, cats: dict) -> object:
        fs = sets[name]
        xt, xv = mf.to_lgbm_frame(tr, fs, cats), mf.to_lgbm_frame(va, fs, cats)
        params = dict(mcfg["lightgbm"])
        stop = params.pop("early_stopping_rounds")
        if name.startswith("xgb"):
            m = xgb.XGBClassifier(
                n_estimators=params["n_estimators"], learning_rate=params["learning_rate"], max_depth=8,
                min_child_weight=1.0, subsample=params["bagging_fraction"], colsample_bytree=params["feature_fraction"],
                reg_lambda=params["lambda_l2"], tree_method="hist", enable_categorical=True, eval_metric="aucpr",
                early_stopping_rounds=stop, n_jobs=params["n_jobs"], random_state=seed,
            )  # fmt: skip
            m.fit(xt, tr[TARGET].to_numpy(), eval_set=[(xv, va[TARGET].to_numpy())], verbose=False)
            return m
        m = lgb.LGBMClassifier(random_state=seed, **params)
        m.fit(xt, tr[TARGET].to_numpy(), eval_set=[(xv, va[TARGET].to_numpy())], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(stop, verbose=False)])  # fmt: skip
        return m

    def evaluate(models: dict, split_col: str, cats: dict) -> tuple[pd.DataFrame, dict]:
        scorers = {n: (sets[n], (lambda b, n=n: models[n].predict_proba(mf.to_lgbm_frame(b, sets[n], cats))[:, 1]))
                   for n in models}  # fmt: skip
        scored = {blk: mf.score_parquet(str(feat_path), EVAL_COLS, scorers, mcfg["score_batch_size"],
                                        where={split_col: blk}) for blk in ("valid", "test")}  # fmt: skip
        rows = []
        for n in models:
            yv, sv = scored["valid"][TARGET].to_numpy(), scored["valid"][f"score_{n}"].to_numpy()
            yt, st = scored["test"][TARGET].to_numpy(), scored["test"][f"score_{n}"].to_numpy()
            r_star, f1v = best_rate_by_f1(yv, sv, ALERT_RATES)
            rows.append({"model": n, "valid_pr_auc": average_precision_score(yv, sv),
                         "test_pr_auc": average_precision_score(yt, st),
                         "test_recall@0.5%": recall_at_alert_rate(yt, st, 0.005),
                         "test_precision@0.5%": precision_at_alert_rate(yt, st, 0.005), "alert_rate": r_star,
                         "valid_f1": f1v, "test_f1": f1_at_alert_rate(yt, st, r_star)})  # fmt: skip
        return pd.DataFrame(rows).set_index("model"), scored

    rep.section("4. Our split: does the two-hop graph add to step 3?")
    tr, va = samples[("block", "train")], samples[("block", "valid")]
    cats = mf.learn_categories(tr)
    ours = {}
    for n in sets:
        t1 = time.time()
        ours[n] = fit(n, tr, va, cats)
        it = ours[n].best_iteration_ if hasattr(ours[n], "best_iteration_") else ours[n].best_iteration
        rep.log(f"{n}: {len(sets[n])} features, best iteration {it}, {time.time() - t1:,.0f} s")
    res, scored = evaluate(ours, "block", cats)
    rep.log(fmt(res))
    rep.log(
        f"test base rate {scored['test'][TARGET].mean():.5f}; step 3 (other sample of the same rows): "
        "LightGBM test PR-AUC 0.6036, F1 0.5839"
    )

    # -------------------------------------------------------------------------------------------- 5. best model
    best = res["valid_pr_auc"].idxmax()
    rep.section(f"5. Our split, best on validation: {best}; where does the graph help?")
    d = scored["test"]
    y = d[TARGET].to_numpy(dtype=np.int8)
    s = d[f"score_{best}"].to_numpy()
    groups = d["from_entity_id"].astype("string").fillna("NA").to_numpy()
    boot = cluster_bootstrap(groups, lambda idx: float(average_precision_score(y[idx], s[idx])), n_boot=N_BOOT)
    rep.log(
        f"{best}: test PR-AUC {average_precision_score(y, s):.4f}, 95 % interval by sender entity "
        f"[{np.quantile(boot, 0.025):.4f}, {np.quantile(boot, 0.975):.4f}]"
    )
    comp = ["lgbm_step3", best] if best != "lgbm_step3" else ["lgbm_step3", "lgbm_graph"]
    for n in comp:
        d[f"flag_{n}"] = top_k_mask(d[f"score_{n}"].to_numpy(), 0.005)
    lab = d[d[TARGET] == 1].copy()
    lab["pattern"] = lab["pattern_type"].astype("string").fillna("<no documented pattern>")
    lab["attempt"] = np.select(
        [lab["attempt_id"] < 0, lab["attempt_started_before"] == 1],
        ["no documented attempt", "attempt started before test"],
        "attempt started in test",
    )
    for seg in ("pattern", "attempt", "sender_laundered_in_train"):
        t = lab.groupby(seg).agg(
            laundering=(TARGET, "size"), **{f"recall@0.5%_{n}": (f"flag_{n}", "mean") for n in comp}
        )
        rep.log(f"test recall at 0.5 % alerts by {seg}, step 3 vs graph:")
        rep.log(fmt(t.sort_values("laundering", ascending=False)))
    if best.startswith("lgbm"):
        imp = pd.Series(ours[best].booster_.feature_importance("gain"), index=sets[best])
    else:
        imp = pd.Series(ours[best].feature_importances_, index=sets[best])
    imp = (imp / imp.sum()).sort_values(ascending=False)
    rep.log("feature importance (share), top 20:")
    rep.log(fmt(imp.head(20).to_frame("share")))
    rep.log(f"share of the graph features: {imp.reindex(mf.GRAPH).sum():.1%}")
    fig, ax = plt.subplots(figsize=(8, 5))
    top = imp.head(20)[::-1]
    colors = ["#55A868" if c in mf.GRAPH else "#DD8452" if c in mf.ARTEFACTS else "#4C72B0" for c in top.index]
    ax.barh(top.index, 100 * top.to_numpy(), color=colors)
    ax.set_xlabel("Share of importance (%)")
    ax.set_title(f"HI-Medium, {best}: top 20 (green = two-hop graph, orange = artefact)")
    fig.tight_layout()
    fig.savefig(repo_path(FIG_DIR) / "p2b_04m_importance.png", dpi=130)
    plt.close(fig)

    # -------------------------------------------------------------------------------------------- 6. IBM split
    rep.section("6. IBM's split (60 / 20 / 20 by transaction count, tail included): comparison on their terms")
    tr_i, va_i = samples[("ibm_block", "train")], samples[("ibm_block", "valid")]
    cats_i = mf.learn_categories(tr_i)
    fams = [n for n in ("lgbm_graph", "xgb_graph") if n in sets]
    ibm_models = {n: fit(n, tr_i, va_i, cats_i) for n in fams}
    res_i, _ = evaluate(ibm_models, "ibm_block", cats_i)
    rep.log(fmt(res_i))
    rep.log("IBM paper, HI-Medium, test F1 (%): " + ", ".join(f"{k} {v}" for k, v in IBM_HI_MEDIUM.items()))
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    names = [f"ours: {n} (IBM split)" for n in res_i.index] + [f"IBM: {k}" for k in IBM_HI_MEDIUM]
    vals = list(100 * res_i["test_f1"]) + list(IBM_HI_MEDIUM.values())
    ax.barh(names[::-1], vals[::-1], color=["#8172B3"] * len(IBM_HI_MEDIUM) + ["#4C72B0"] * len(res_i))
    for i, v in enumerate(vals[::-1]):
        ax.text(v, i, f"  {v:.1f} %", va="center", fontsize=8)
    ax.set_xlabel("Test F1 of the laundering class (%), IBM's 60 / 20 / 20 split")
    ax.set_title("HI-Medium on IBM's own split")
    fig.tight_layout()
    fig.savefig(repo_path(FIG_DIR) / "p2b_04m_ibm_split.png", dpi=130)
    plt.close(fig)

    # -------------------------------------------------------------------------------------------- 7. output
    rep.section("7. Output")
    joblib.dump({"ours": ours, "ibm": ibm_models, "categories": cats, "categories_ibm": cats_i, "thresholds": thr},
                interim / "models" / "p2b_04_models.joblib")  # fmt: skip
    rep.log(f"models saved (not versioned); run time: {time.time() - t0:,.0f} s")
    rep.save()
    spark.stop()


if __name__ == "__main__":
    main()
