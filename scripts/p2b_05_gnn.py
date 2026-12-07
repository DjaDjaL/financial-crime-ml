"""Project 2B, step 5 on HI-Medium: a GNN on the daily-refreshed account graph, compared and combined with LightGBM.

Run from the repository root (after step 4; uses the GPU):
    uv run --extra deep --extra aml python scripts/p2b_05_gnn.py
    uv run --extra deep --extra aml python scripts/p2b_05_gnn.py --skip-spark   (reuse section 1's parquet files)
Reads:   the step-4 checkpoints in data/interim/medium (aml_all_base / rules / behaviour / graph) and the step-4
         models (models/p2b_04_models.joblib); configs/gnn_aml.yaml, rules_medium.yaml, spark.yaml
Writes:  data/interim/medium/gnn_*.parquet, lgbm_eval.parquet, models/p2b_05_gnn.pt (not versioned);
         reports/p2b_05_gnn_medium.txt, reports/figures/p2b_05m_gnn.png

Sections:
 1. Spark: account ids, the (pair, day) table that every daily graph is built from, the transactions to score,
    and the step-4 feature table for LightGBM (keyed by tx_id). Spark is then stopped (memory for PyTorch).
 2. PyTorch: train the GNN on the GPU, one training day per step, early stopping on validation.
 3. Score every validation and test transaction with the graph of the days BEFORE it.
 4. Compare GNN, LightGBM (step 4) and their combination (a logistic regression on the two scores, fitted on
    VALIDATION only), overall and on laundering without a documented pattern (the frontier of steps 3-4).
"""

from __future__ import annotations

import copy
import sys
import time

import matplotlib

matplotlib.use("Agg")
import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from fincrime.aml import gnn  # noqa: E402
from fincrime.aml import model_features as mf  # noqa: E402
from fincrime.aml import spark_rules as sr  # noqa: E402
from fincrime.aml.data import TARGET  # noqa: E402
from fincrime.common.config import load_yaml, repo_path  # noqa: E402
from fincrime.common.metrics import best_rate_by_f1, f1_at_alert_rate, recall_at_alert_rate  # noqa: E402
from fincrime.common.report import TextReport  # noqa: E402
from fincrime.common.stats import cluster_bootstrap  # noqa: E402

FIG_DIR = "reports/figures"
ALERT_RATES = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02)
NUM = ["log_amount_usd", "hour_n", "weekday_n", "cross_currency", "same_bank", "self_transfer", "new_pair"]
CAT = ["payment_format", "payment_currency", "receiving_currency"]
EVAL = ["tx_id", "from_id", "to_id", "day", "block", TARGET, "attempt_id", "pattern_type", "from_entity_id"]


def fmt(t: pd.DataFrame) -> str:
    return t.to_string(float_format=lambda v: f"{v:,.4f}")


def spark_prepare(interim, rep: TextReport) -> None:
    """Section 1: everything heavy, in Spark, written to parquet; Spark is stopped at the end."""
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    from fincrime.aml.spark_table import model_table
    from fincrime.common.spark import get_spark

    spark = get_spark("p2b_05_gnn_medium")
    rcfg = sr.RuleConfigV2.from_dict(load_yaml("configs/rules_medium.yaml"))
    cfg = load_yaml("configs/gnn_aml.yaml")
    base = spark.read.parquet(str(interim / "aml_all_base.parquet")).filter(F.col("block") != "tail")
    rules = spark.read.parquet(str(interim / "aml_all_rules.parquet")).select("tx_id", "new_pair")
    # dense account ids 0..N-1 (row_number over 2 million keys: one partition, acceptable at this size)
    keys = base.select(F.col("from_key").alias("k")).union(base.select(F.col("to_key").alias("k"))).distinct()
    ids = keys.withColumn("nid", (F.row_number().over(Window.orderBy("k")) - 1).cast("int"))
    ids.write.mode("overwrite").parquet(str(interim / "gnn_accounts.parquet"))
    ids = spark.read.parquet(str(interim / "gnn_accounts.parquet"))
    tx = (base.join(rules, "tx_id")
          .join(ids.withColumnRenamed("k", "from_key").withColumnRenamed("nid", "from_id"), "from_key")
          .join(ids.withColumnRenamed("k", "to_key").withColumnRenamed("nid", "to_id"), "to_key"))  # fmt: skip
    # one row per (pair, day): the material of every daily graph (self-transfers are not edges)
    (tx.filter(F.col("self_transfer") == 0).groupBy("from_id", "to_id", "day")
     .agg(F.count(F.lit(1)).alias("cnt"), F.sum("amount_usd").alias("usd"))
     .write.mode("overwrite").parquet(str(interim / "gnn_pair_day.parquet")))  # fmt: skip
    tx = (tx.withColumn("log_amount_usd", F.log1p("amount_usd"))
          .withColumn("hour_n", F.col("hour") / 23.0)
          .withColumn("weekday_n", ((F.col("day") + 3) % 7) / 6.0))  # fmt: skip
    cols = sorted(set(EVAL) | set(NUM) | set(CAT))
    seed, rate = cfg["seed"], cfg["neg_sample_rate"]
    sample = (F.col(TARGET) == 1) | (F.rand(seed) < rate)
    tx.filter((F.col("block") == "train") & sample).select(*cols).write.mode("overwrite").parquet(
        str(interim / "gnn_tx_train.parquet"))  # fmt: skip
    tx.filter((F.col("block") == "valid") & sample).select(*cols).write.mode("overwrite").parquet(
        str(interim / "gnn_tx_validsample.parquet"))  # fmt: skip
    tx.filter(F.col("block").isin("valid", "test")).select(*cols).write.mode("overwrite").partitionBy("block").parquet(
        str(interim / "gnn_tx_eval.parquet"))  # fmt: skip
    table, _ = model_table(spark, interim, rcfg)
    (table.filter(F.col("block").isin("valid", "test")).select("tx_id", "block", *mf.FULL_GRAPH)
     .write.mode("overwrite").partitionBy("block").parquet(str(interim / "lgbm_eval.parquet")))  # fmt: skip
    n_acc = ids.count()
    rep.log(f"Spark: {n_acc:,} accounts; (pair, day) rows, training sample, validation sample, valid + test rows "
            f"and the LightGBM table written; Spark stopped")  # fmt: skip
    spark.stop()


def encode(df: pd.DataFrame, levels: dict[str, dict[str, int]], device: torch.device) -> tuple[torch.Tensor, ...]:
    """Tensors for the GNN: account ids, numeric features, categorical codes (0 = level unseen in training)."""
    src = torch.as_tensor(df["from_id"].to_numpy(np.int64), device=device)
    dst = torch.as_tensor(df["to_id"].to_numpy(np.int64), device=device)
    num = torch.as_tensor(df[NUM].astype("float32").fillna(0).to_numpy(), device=device)
    cat = torch.as_tensor(np.stack([df[c].astype("string").map(levels[c]).fillna(0).astype("int64").to_numpy()
                                    for c in CAT], axis=1), device=device)  # fmt: skip
    return src, dst, num, cat


def predict_day(model: gnn.EdgeGNN, g: gnn.GraphData, d: int, df: pd.DataFrame, levels: dict, device: torch.device,
                batch: int) -> np.ndarray:  # fmt: skip
    """Scores (probabilities) of the transactions of day d, with the graph of days < d."""
    model.eval()
    out = []
    with torch.no_grad():
        h = model.embed(gnn.snapshot(g, d))
        for i in range(0, len(df), batch):
            src, dst, num, cat = encode(df.iloc[i : i + batch], levels, device)
            out.append(torch.sigmoid(model.score(h, src, dst, num, cat)).float().cpu().numpy())
    return np.concatenate(out) if out else np.array([], dtype=np.float32)


def main() -> None:
    rep = TextReport("p2b_05_gnn_medium")
    t0 = time.time()
    interim = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"])
    cfg = load_yaml("configs/gnn_aml.yaml")
    repo_path(FIG_DIR).mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rep.section("1. Spark preparation")
    t1 = time.time()
    prepared = ["gnn_accounts", "gnn_pair_day", "gnn_tx_train", "gnn_tx_validsample", "gnn_tx_eval", "lgbm_eval"]
    if "--skip-spark" in sys.argv and all((interim / f"{n}.parquet").exists() for n in prepared):
        rep.log("--skip-spark: the parquet files of a previous run are reused (same data, same samples)")
    else:
        spark_prepare(interim, rep)
    rep.log(f"{time.time() - t1:,.0f} s")

    rep.section("2. GNN training (GPU)")
    rep.log(f"device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'no GPU'}), "
            f"torch {torch.__version__}")  # fmt: skip
    pd_ = pd.read_parquet(interim / "gnn_pair_day.parquet")
    n_nodes = int(pd.read_parquet(interim / "gnn_accounts.parquet", columns=["nid"])["nid"].max()) + 1
    g = gnn.graph_from_pair_days(pd_["from_id"].to_numpy(), pd_["to_id"].to_numpy(), pd_["day"].to_numpy(),
                                 pd_["cnt"].to_numpy(), pd_["usd"].to_numpy(), n_nodes).to(device)  # fmt: skip
    rep.log(f"graph material: {n_nodes:,} accounts, {len(g.pair_src):,} pairs, {len(pd_):,} (pair, day) rows")
    del pd_
    tr = pd.read_parquet(interim / "gnn_tx_train.parquet")
    va = pd.read_parquet(interim / "gnn_tx_validsample.parquet")
    levels = {c: {v: i + 1 for i, v in enumerate(sorted(tr[c].dropna().astype(str).unique()))} for c in CAT}
    model = gnn.EdgeGNN(len(NUM), [len(levels[c]) for c in CAT], cfg["hidden"], cfg["layers"], cfg["cat_dim"]).to(
        device
    )
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = torch.nn.BCEWithLogitsLoss()
    train_days = sorted(tr["day"].unique())
    by_day = {int(d): tr[tr["day"] == d] for d in train_days}
    best_ap, best_state, best_epoch, wait = -1.0, None, 0, 0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t1 = time.time()
        losses = []
        for d in np.random.permutation(train_days):
            rows = by_day[int(d)]
            src, dst, num, cat = encode(rows, levels, device)
            y = torch.as_tensor(rows[TARGET].to_numpy(np.float32), device=device)
            snap = gnn.snapshot(g, int(d))  # graph of days < d: built without gradients (no parameters inside)
            logits = model.score(model.embed(snap), src, dst, num, cat)
            loss = loss_fn(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss))
        scores = np.concatenate([predict_day(model, g, int(d), va[va["day"] == d], levels, device, cfg["score_batch"])
                                 for d in sorted(va["day"].unique())])  # fmt: skip
        y_va = np.concatenate([va.loc[va["day"] == d, TARGET].to_numpy() for d in sorted(va["day"].unique())])
        ap = average_precision_score(y_va, scores)
        rep.log(f"epoch {epoch:>2}: train loss {np.mean(losses):.4f}, validation-sample PR-AUC {ap:.4f}, "
                f"{time.time() - t1:,.0f} s")  # fmt: skip
        if ap > best_ap:
            best_ap, best_state, best_epoch, wait = ap, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    rep.log(
        f"best epoch {best_epoch} (validation-sample PR-AUC {best_ap:.4f}); "
        f"GPU memory peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB"
        if device.type == "cuda"
        else ""
    )
    torch.save({"state": best_state, "levels": levels, "cfg": cfg}, interim / "models" / "p2b_05_gnn.pt")

    rep.section("3. Scoring every validation and test transaction (graph of the days before)")
    parts = []
    for blk in ("valid", "test"):
        ev = pd.read_parquet(interim / "gnn_tx_eval.parquet" / f"block={blk}")
        ev["block"] = blk
        for d in sorted(ev["day"].unique()):
            day_rows = ev[ev["day"] == d].copy()
            day_rows["score_gnn"] = predict_day(model, g, int(d), day_rows, levels, device, cfg["score_batch"])
            parts.append(day_rows[EVAL + ["score_gnn"]])
    gs = pd.concat(parts, ignore_index=True)
    del parts
    step4 = joblib.load(interim / "models" / "p2b_04_models.joblib")
    lgbm, cats = step4["ours"]["lgbm_graph"], step4["categories"]
    feats = mf.FULL_GRAPH
    ls = mf.score_parquet(
        str(interim / "lgbm_eval.parquet"),
        ["tx_id", "block"],
        {"lgbm": (feats, lambda b: lgbm.predict_proba(mf.to_lgbm_frame(b, feats, cats))[:, 1])},
    )
    d = gs.merge(ls[["tx_id", "score_lgbm"]], on="tx_id", how="inner", validate="one_to_one")
    rep.log(f"{len(d):,} transactions scored by both models ({len(gs):,} GNN, {len(ls):,} LightGBM)")

    rep.section("4. GNN vs LightGBM vs combination")

    def logit(p: np.ndarray) -> np.ndarray:
        p = np.clip(p.astype("float64"), 1e-7, 1 - 1e-7)
        return np.log(p / (1 - p))

    va_d, te_d = d[d["block"] == "valid"].copy(), d[d["block"] == "test"].copy()
    stack = LogisticRegression(max_iter=1000).fit(
        np.c_[logit(va_d["score_lgbm"].to_numpy()), logit(va_d["score_gnn"].to_numpy())], va_d[TARGET].to_numpy()
    )
    rep.log(f"combination fitted on VALIDATION: weight LightGBM {stack.coef_[0][0]:+.3f}, GNN {stack.coef_[0][1]:+.3f}")
    for part in (va_d, te_d):
        part["score_combo"] = stack.predict_proba(np.c_[logit(part["score_lgbm"].to_numpy()),
                                                        logit(part["score_gnn"].to_numpy())])[:, 1]  # fmt: skip
    rows = []
    nopat_te = te_d["attempt_id"].to_numpy() < 0
    for m in ("gnn", "lgbm", "combo"):
        yv, sv = va_d[TARGET].to_numpy(), va_d[f"score_{m}"].to_numpy()
        yt, st = te_d[TARGET].to_numpy(), te_d[f"score_{m}"].to_numpy()
        r_star, f1v = best_rate_by_f1(yv, sv, ALERT_RATES)
        k = max(1, int(0.005 * len(st)))
        flag = np.zeros(len(st), dtype=bool)
        flag[np.argsort(-st, kind="stable")[:k]] = True
        rows.append({"model": m, "valid_pr_auc": average_precision_score(yv, sv),
                     "test_pr_auc": average_precision_score(yt, st),
                     "test_recall@0.5%": recall_at_alert_rate(yt, st, 0.005),
                     "alert_rate": r_star, "test_f1": f1_at_alert_rate(yt, st, r_star),
                     "test_recall@0.5%_no_pattern": flag[(yt == 1) & nopat_te].mean(),
                     "test_recall@0.5%_patterns": flag[(yt == 1) & ~nopat_te].mean()})  # fmt: skip
    res = pd.DataFrame(rows).set_index("model")
    rep.log(fmt(res))
    best = res["valid_pr_auc"].idxmax()
    yt, st = te_d[TARGET].to_numpy(), te_d[f"score_{best}"].to_numpy()
    groups = te_d["from_entity_id"].astype("string").fillna("NA").to_numpy()
    boot = cluster_bootstrap(groups, lambda idx: float(average_precision_score(yt[idx], st[idx])), n_boot=100)
    rep.log(
        f"best on validation: {best}; test PR-AUC {average_precision_score(yt, st):.4f}, 95 % interval "
        f"[{np.quantile(boot, 0.025):.4f}, {np.quantile(boot, 0.975):.4f}]"
    )
    rep.log("IBM paper, HI-Medium (their split, tail in test): GIN 42.3 %, PNA 59.7 %, GFP + XGBoost 65.7 % F1")

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    axs[0].bar(res.index, res["test_pr_auc"], color=["#8172B3", "#4C72B0", "#55A868"])
    axs[0].set_title("Test PR-AUC")
    axs[1].bar(res.index, 100 * res["test_recall@0.5%_no_pattern"], color=["#8172B3", "#4C72B0", "#55A868"])
    axs[1].set_title("Test recall at 0.5 % alerts, laundering without a pattern (%)")
    for ax, col, mult in ((axs[0], "test_pr_auc", 1), (axs[1], "test_recall@0.5%_no_pattern", 100)):
        for i, v in enumerate(res[col] * mult):
            ax.text(i, v, f"{v:.3f}" if mult == 1 else f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("HI-Medium: GNN (daily graph, past only) vs LightGBM vs combination")
    fig.tight_layout()
    fig.savefig(repo_path(FIG_DIR) / "p2b_05m_gnn.png", dpi=130)
    plt.close(fig)
    rep.section("5. Output")
    rep.log(f"run time: {time.time() - t0:,.0f} s")
    rep.save()


if __name__ == "__main__":
    main()
