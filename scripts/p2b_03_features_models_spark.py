"""Project 2B, step 3 on HI-Medium: behaviour, flow and pair features with PySpark, then the first models.

Run from the repository root (after step 2 on HI-Medium):
    uv run python scripts/p2b_03_features_models_spark.py
Reads:   data/interim/medium/aml_step2_base.parquet (tx_id, block) and aml_rules.parquet (rule features), step 2;
         configs/rules_medium.yaml, configs/model_aml.yaml, configs/spark.yaml
Writes:  data/interim/medium/aml_behaviour.parquet       tx_id + past-only behaviour features (checkpoint)
         data/interim/medium/aml_features.parquet        all features + evaluation columns, train / valid / test
         data/interim/medium/aml_train_sample.parquet    all train laundering + 5 % of the rest (for pandas)
         data/interim/medium/aml_valid_sample.parquet    same on validation (LightGBM early stopping only)
         data/interim/medium/models/                     the fitted models (not versioned)
         reports/p2b_03_features_models_medium.txt, reports/figures/p2b_03m_*.png

Sections:
 1. Behaviour features in Spark (account stream + pair stream, past only).
 2. One feature table: static columns + rule features + rule flags (step-2 thresholds, re-learned on train) +
    behaviour features + evaluation-only columns (segments). What separates laundering on train (medians).
 3. Samples for pandas: all positives + 5 % of negatives (train; validation for early stopping).
 4. Four models: logistic on the 5 rule flags (one weight per rule), logistic on all numbers, LightGBM on all
    features, LightGBM without the simulator artefacts.
 5. Scores on the FULL validation and test blocks (batch by batch), metrics, F1 at the alert rate chosen on
    validation, comparison with the rules of step 2 and with IBM.
 6. The best model: bootstrap interval, segments (attempt started before test; sender already laundering in train),
    recall by pattern, feature importance.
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
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from fincrime.aml import model_features as mf  # noqa: E402
from fincrime.aml import spark_features as sf  # noqa: E402
from fincrime.aml import spark_rules as sr  # noqa: E402
from fincrime.aml.data import TARGET  # noqa: E402
from fincrime.common.config import load_yaml, repo_path  # noqa: E402
from fincrime.common.metrics import (  # noqa: E402
    best_rate_by_f1,
    f1_at_alert_rate,
    precision_at_alert_rate,
    ranking_metrics,
    recall_at_alert_rate,
)
from fincrime.common.report import TextReport  # noqa: E402
from fincrime.common.spark import get_spark  # noqa: E402
from fincrime.common.stats import cluster_bootstrap  # noqa: E402

FIG_DIR = "reports/figures"
ALERT_RATES = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02)
N_BOOT = 100
RULES_STEP2_TEST = {"pr_auc": 0.0079, "recall@0.5%": 0.1263, "f1": 0.0497}  # step-2 report (Medium), for the table
IBM_HI_MEDIUM = (
    "IBM paper, HI-Medium (their split): GIN 42.3 %, PNA 59.7 %, GFP + LightGBM 59.5 %, GFP + XGBoost 65.7 %"
)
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

    rep = TextReport("p2b_03_features_models_medium")
    t0 = time.time()
    interim = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"])
    model_dir = interim / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    repo_path(FIG_DIR).mkdir(parents=True, exist_ok=True)
    rcfg = sr.RuleConfigV2.from_dict(load_yaml("configs/rules_medium.yaml"))
    mcfg = load_yaml("configs/model_aml.yaml")
    for feature_list in mf.FEATURE_SETS.values():
        mf.check_no_leak(feature_list)  # stops here if any feature list contains a label or an identifier

    spark = get_spark("p2b_03_features_models_medium")
    conf = spark.sparkContext.getConf()
    rep.section("0. Spark session")
    rep.log(
        f"Spark {spark.version} | master {conf.get('spark.master')} | driver memory {conf.get('spark.driver.memory')}"
    )

    # -------------------------------------------------------------------------------------------- 1. behaviour
    rep.section("1. Behaviour, flow and pair features (Spark windows, past only)")
    base = spark.read.parquet(str(interim / "aml_step2_base.parquet"))  # tx_id frozen in step 2
    rules = spark.read.parquet(str(interim / "aml_rules.parquet"))
    t1 = time.time()
    beh_path = interim / "aml_behaviour.parquet"
    inp = base.select("tx_id", "timestamp", "from_key", "to_key", "amount_usd", "self_transfer").join(
        rules.select("tx_id", "new_pair"), "tx_id")  # fmt: skip
    sf.behaviour_features(inp).write.mode("overwrite").parquet(str(beh_path))
    beh = spark.read.parquet(str(beh_path))
    rep.log(f"{len(sf.BEHAVIOUR_FEATURES)} features for {beh.count():,} transactions in {time.time() - t1:,.0f} s "
            f"-> {beh_path.name}")  # fmt: skip

    # -------------------------------------------------------------------------------------------- 2. one table
    rep.section("2. One feature table (train / valid / test; burn-in is history only)")
    full = base.join(rules, "tx_id").join(beh, "tx_id")
    train_rules = full.filter(F.col("block") == "train")
    thr = sr.learn_thresholds(train_rules, rcfg)  # same thresholds as step 2 (same data, same function)
    rep.log(f"rule thresholds re-learned on train (identical to step 2): {thr}")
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
    first_of = F.create_map(*[x for n, a, _ in sr.check_split(load_yaml("configs/split_aml_medium.yaml"))
                              for x in (F.lit(n), F.lit(a))])  # fmt: skip
    table = (
        sr.add_flags(full.filter(F.col("block").isin("train", "valid", "test")), rcfg, thr)
        .join(F.broadcast(launderers), F.col("from_key") == F.col("k"), "left").drop("k")
        .join(F.broadcast(starts), "attempt_id", "left")
        .withColumn("sender_laundered_in_train", F.coalesce("sender_laundered_in_train", F.lit(0)))
        .withColumn("attempt_started_before",
                    (F.coalesce("start_day", F.lit(999)) < F.try_element_at(first_of, F.col("block"))).cast("int"))
        .withColumn("log_amount_usd", F.log1p("amount_usd"))
        .withColumn("weekday", ((F.col("day") + 3) % 7).cast("int"))  # day 0 = Thursday -> 3 (Monday = 0)
        .withColumn("pass_ratio", F.expr("try_divide(sent_usd, received_usd)"))
    )  # fmt: skip
    keep = sorted(set(mf.FULL) | set(mf.FORBIDDEN & set(table.columns)) | set(EVAL_COLS))
    feat_path = interim / "aml_features.parquet"
    table.select(*keep).write.mode("overwrite").partitionBy("block").parquet(str(feat_path))
    feats = spark.read.parquet(str(feat_path))
    rep.log(f"feature table: {len(mf.FULL)} model columns + evaluation columns -> {feat_path.name}")
    show = ["s_secs_since_last_in", "s_recv_usd_24h", "s_in_new_72h", "s_age_secs", "r_in_cnt_72h", "pair_cnt_before",
            "pass_ratio", "log_amount_usd"]  # fmt: skip
    med = feats.filter(F.col("block") == "train").groupBy(TARGET).agg(
        *[F.percentile_approx(c, 0.5, 10_000).alias(c) for c in show]).collect()  # fmt: skip
    med_t = pd.DataFrame([r.asDict() for r in med]).set_index(TARGET).T
    rep.log("medians on train, legitimate (0) vs laundering (1) (nan = never seen before in the data):")
    rep.log(fmt(med_t))

    # -------------------------------------------------------------------------------------------- 3. samples
    rep.section("3. Samples for pandas")
    seed, r_tr, r_va = mcfg["seed"], mcfg["neg_sample_rate"], mcfg["valid_neg_sample_rate"]
    cols = sorted(set(mf.FULL) | {TARGET})
    for blk, rate, name in (("train", r_tr, "aml_train_sample.parquet"), ("valid", r_va, "aml_valid_sample.parquet")):
        (feats.filter((F.col("block") == blk) & ((F.col(TARGET) == 1) | (F.rand(seed) < rate)))
         .select(*cols).write.mode("overwrite").parquet(str(interim / name)))  # fmt: skip
    tr = pd.read_parquet(interim / "aml_train_sample.parquet")
    va = pd.read_parquet(interim / "aml_valid_sample.parquet")
    rep.log(
        f"train sample: {len(tr):,} rows, {int(tr[TARGET].sum()):,} laundering ({tr[TARGET].mean():.2%}); "
        f"valid sample (early stopping only): {len(va):,} rows, {int(va[TARGET].sum()):,} laundering"
    )
    cats = mf.learn_categories(tr)
    y_tr, y_va = tr[TARGET].to_numpy(), va[TARGET].to_numpy()

    # -------------------------------------------------------------------------------------------- 4. models
    rep.section("4. Models (fitted on the train sample)")
    models: dict[str, object] = {}
    lr = mcfg["logistic"]
    for name in ("rules_only", "linear"):
        t1 = time.time()
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=lr["C"], max_iter=lr["max_iter"]))  # fmt: skip
        pipe.fit(mf.to_linear_matrix(tr, mf.FEATURE_SETS[name]), y_tr)
        models[name] = pipe
        rep.log(f"{name}: logistic regression on {len(mf.FEATURE_SETS[name])} columns, {time.time() - t1:,.0f} s")
    w = pd.Series(models["rules_only"][-1].coef_[0], index=mf.RULE_FLAGS)
    rep.log(
        "rules_only: learned weight per rule (on standardised flags; step 2 gave each rule weight 1): "
        + ", ".join(f"{k[5:]} {v:+.2f}" for k, v in w.sort_values(ascending=False).items())
    )
    params = dict(mcfg["lightgbm"])
    stop = params.pop("early_stopping_rounds")
    for name in ("full", "no_artefacts"):
        t1 = time.time()
        fs = mf.FEATURE_SETS[name]
        m = lgb.LGBMClassifier(random_state=seed, **params)
        m.fit(mf.to_lgbm_frame(tr, fs, cats), y_tr, eval_set=[(mf.to_lgbm_frame(va, fs, cats), y_va)],
              eval_metric="average_precision", callbacks=[lgb.early_stopping(stop, verbose=False)])  # fmt: skip
        models[name] = m
        rep.log(
            f"{name}: LightGBM on {len(fs)} features, best iteration {m.best_iteration_}, {time.time() - t1:,.0f} s"
        )
    joblib.dump({"models": models, "categories": cats, "rule_thresholds": thr}, model_dir / "p2b_03_models.joblib")

    # -------------------------------------------------------------------------------------------- 5. evaluation
    rep.section("5. Scores on the FULL validation and test blocks")

    def scorer(name: str):
        fs = mf.FEATURE_SETS[name]
        if name in ("rules_only", "linear"):
            return fs, lambda b: models[name].predict_proba(mf.to_linear_matrix(b, fs))[:, 1]
        return fs, lambda b: models[name].predict_proba(mf.to_lgbm_frame(b, fs, cats))[:, 1]

    scorers = {n: scorer(n) for n in mf.FEATURE_SETS}
    scored = {blk: mf.score_parquet(str(feat_path / f"block={blk}"), EVAL_COLS, scorers, mcfg["score_batch_size"])
              for blk in ("valid", "test")}  # fmt: skip
    rows = []
    for name in mf.FEATURE_SETS:
        r = {"model": name}
        for blk in ("valid", "test"):
            d = scored[blk]
            y, s = d[TARGET].to_numpy(dtype=np.int8), d[f"score_{name}"].to_numpy()
            r[f"{blk}_pr_auc"] = ranking_metrics(y, s)["pr_auc"]
            # note: ranking_metrics formats the rate with no decimal ("recall@0%" for 0.5 %): call the functions
            r[f"{blk}_recall@0.5%"] = recall_at_alert_rate(y, s, 0.005)
            r[f"{blk}_precision@0.5%"] = precision_at_alert_rate(y, s, 0.005)
        rate, f1v = best_rate_by_f1(scored["valid"][TARGET].to_numpy(), scored["valid"][f"score_{name}"].to_numpy(),
                                    ALERT_RATES)  # fmt: skip
        r["alert_rate"], r["valid_f1"] = rate, f1v
        r["test_f1"] = f1_at_alert_rate(
            scored["test"][TARGET].to_numpy(), scored["test"][f"score_{name}"].to_numpy(), rate
        )
        rows.append(r)
    res = pd.DataFrame(rows).set_index("model")
    rep.log(fmt(res))
    rep.log(
        f"step-2 rules (equal weights), test: PR-AUC {RULES_STEP2_TEST['pr_auc']}, recall@0.5% "
        f"{RULES_STEP2_TEST['recall@0.5%']}, F1 {RULES_STEP2_TEST['f1']}"
    )
    rep.log(f"test base rate {scored['test'][TARGET].mean():.5f} (= PR-AUC of a random score)")
    rep.log(IBM_HI_MEDIUM)

    # -------------------------------------------------------------------------------------------- 6. best model
    best = res["valid_pr_auc"].idxmax()  # chosen on VALIDATION
    rep.section(f"6. Best model on validation: {best}")
    d = scored["test"]
    y, s = d[TARGET].to_numpy(dtype=np.int8), d[f"score_{best}"].to_numpy()
    groups = d["from_entity_id"].astype("string").fillna("NA").to_numpy()
    boot = cluster_bootstrap(groups, lambda idx: float(average_precision_score(y[idx], s[idx])), n_boot=N_BOOT)
    rep.log(
        f"test PR-AUC {average_precision_score(y, s):.4f}, 95 % interval by sender entity "
        f"[{np.quantile(boot, 0.025):.4f}, {np.quantile(boot, 0.975):.4f}] ({N_BOOT} resamples)"
    )
    rate = float(res.loc[best, "alert_rate"])
    for r_ in (0.005, rate):
        d[f"flag_{r_:.2%}"] = top_k_mask(s, r_)
    lab = d[d[TARGET] == 1].copy()
    lab["attempt"] = np.select(
        [lab["attempt_id"] < 0, lab["attempt_started_before"] == 1],
        ["no documented attempt", "attempt started before test"],
        "attempt started in test",
    )
    flag_cols = [f"flag_{r_:.2%}" for r_ in (0.005, rate)]
    for seg in ("attempt", "sender_laundered_in_train"):
        t = lab.groupby(seg).agg(laundering=(TARGET, "size"), **{f"recall@{c[5:]}": (c, "mean") for c in flag_cols})
        rep.log(f"test recall by {seg}:")
        rep.log(fmt(t))
    lab["pattern"] = lab["pattern_type"].astype("string").fillna("<no documented pattern>")
    tab = lab.groupby("pattern").agg(laundering=(TARGET, "size"), **{f"recall@{c[5:]}": (c, "mean") for c in flag_cols})
    tab = tab.sort_values("laundering", ascending=False)
    rep.log("test recall by pattern:")
    rep.log(fmt(tab))
    if best in ("full", "no_artefacts"):
        imp = pd.Series(models[best].booster_.feature_importance("gain"), index=mf.FEATURE_SETS[best])
        imp = (imp / imp.sum()).sort_values(ascending=False)
        rep.log("feature importance (share of total gain), top 20:")
        rep.log(fmt(imp.head(20).to_frame("gain_share")))
        art = imp.reindex(mf.ARTEFACTS).dropna()
        detail = ", ".join(f"{k} {v:.1%}" for k, v in art.items())
        rep.log(f"share of gain from simulator artefacts: {art.sum():.1%} ({detail})")
        fig, ax = plt.subplots(figsize=(8, 5))
        top = imp.head(20)[::-1]
        ax.barh(
            top.index, 100 * top.to_numpy(), color=["#DD8452" if c in mf.ARTEFACTS else "#4C72B0" for c in top.index]
        )
        ax.set_xlabel("Share of total gain (%)")
        ax.set_title(f"HI-Medium, LightGBM ({best}): top 20 features (orange = simulator artefact)")
        fig.tight_layout()
        fig.savefig(repo_path(FIG_DIR) / "p2b_03m_importance.png", dpi=130)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(res.index[::-1], res["test_pr_auc"][::-1], color="#4C72B0")
    ax.axvline(RULES_STEP2_TEST["pr_auc"], color="#C44E52", ls="--", lw=1)
    ax.text(RULES_STEP2_TEST["pr_auc"], -0.6, " step-2 rules", color="#C44E52", fontsize=8)
    for i, v in enumerate(res["test_pr_auc"][::-1]):
        ax.text(v, i, f"  {v:.3f}", va="center", fontsize=8)
    ax.set_xlabel("Test PR-AUC (random = base rate, about 0.001)")
    ax.set_title("HI-Medium: models against the step-2 rules")
    fig.tight_layout()
    fig.savefig(repo_path(FIG_DIR) / "p2b_03m_models.png", dpi=130)
    plt.close(fig)

    # -------------------------------------------------------------------------------------------- 7. output
    rep.section("7. Output")
    rep.log(f"models saved to <interim>/models/p2b_03_models.joblib (not versioned); best on validation: {best}")
    rep.log(f"run time: {time.time() - t0:,.0f} s")
    rep.save()
    spark.stop()


if __name__ == "__main__":
    main()
