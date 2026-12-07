"""Project 2B, step 6 on HI-Medium: the final LightGBM, robust to the seed, calibrated, and explained alert by alert.

Run from the repository root (after steps 4 and 5; no Spark, no GPU):
    uv run --extra aml python scripts/p2b_06_final_model.py
Reads:   data/interim/medium/aml_features_all.parquet (step 4: all features, partitioned by our block and IBM's),
         lgbm_eval.parquet (step 5: validation + test with tx_id), aml_all_base.parquet (transaction details),
         configs/model_aml.yaml
Writes:  data/interim/medium/alerts_test.parquet      the test alerts with details, probability and top reasons
                                                       (the input of the investigation agent)
         data/interim/medium/models/p2b_06_final.joblib   model, categories, calibrator, alert rate, score cut-off
         reports/p2b_06_final_model_medium.txt, reports/figures/p2b_06m_*.png

Sections:
 1. Five seeds on each split (ours, IBM's): mean and standard deviation of PR-AUC and F1, and the average of the five
    models (an ensemble). IBM reports four seeds; one run is one draw.
 2. Calibration of the final model (seed 42, our split): raw scores, prior correction (odds x sampling rate),
    isotonic regression fitted on the FULL validation; Brier score, log loss, calibration error, on test.
 3. Explanations: LightGBM's TreeSHAP contributions for every test alert; global view; top reasons per alert;
    three example alerts.
 4. The alert file for the agent, and the saved model bundle.
"""

from __future__ import annotations

import json
import time

import matplotlib

matplotlib.use("Agg")
import joblib  # noqa: E402
import lightgbm as lgb  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.dataset as ds  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.metrics import average_precision_score, log_loss  # noqa: E402

from fincrime.aml import final_model as fm  # noqa: E402
from fincrime.aml import model_features as mf  # noqa: E402
from fincrime.aml.data import TARGET  # noqa: E402
from fincrime.common.config import load_yaml, repo_path  # noqa: E402
from fincrime.common.metrics import best_rate_by_f1, f1_at_alert_rate, precision_at_alert_rate  # noqa: E402
from fincrime.common.report import TextReport  # noqa: E402

FIG_DIR = "reports/figures"
ALERT_RATES = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02)
FEATS = mf.FULL_GRAPH
DETAILS = ["tx_id", "timestamp", "from_key", "to_key", "amount_usd", "amount_paid", "payment_currency",
           "receiving_currency", "payment_format", "from_entity_id", "to_entity_id", "from_entity_type",
           "to_entity_type", TARGET, "attempt_id", "pattern_type"]  # fmt: skip


def fmt(t: pd.DataFrame) -> str:
    return t.to_string(float_format=lambda v: f"{v:,.4f}")


def fit(tr: pd.DataFrame, va: pd.DataFrame, cats: dict, params: dict, seed: int) -> lgb.LGBMClassifier:
    p = dict(params)
    stop = p.pop("early_stopping_rounds")
    m = lgb.LGBMClassifier(**{**p, "random_state": seed})
    m.fit(
        mf.to_lgbm_frame(tr, FEATS, cats),
        tr[TARGET].to_numpy(),
        eval_set=[(mf.to_lgbm_frame(va, FEATS, cats), va[TARGET].to_numpy())],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(stop, verbose=False)],
    )
    return m


def main() -> None:
    rep = TextReport("p2b_06_final_model_medium")
    t0 = time.time()
    interim = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"])
    mcfg = load_yaml("configs/model_aml.yaml")
    fcfg, params, rate = mcfg["final"], mcfg["lightgbm"], mcfg["neg_sample_rate"]
    feat_all = str(interim / "aml_features_all.parquet")
    repo_path(FIG_DIR).mkdir(parents=True, exist_ok=True)
    mf.check_no_leak(FEATS)

    # -------------------------------------------------------------------------------------------- 1. seeds
    rep.section("1. Five seeds per split")
    final_bundle = {}
    for split_col, label in (("block", "our split (test = days 13-15, no tail)"),
                             ("ibm_block", "IBM split (60 / 20 / 20, tail in test)")):  # fmt: skip
        models, cats_by_seed = {}, {}
        for seed in fcfg["seeds"]:
            t1 = time.time()
            tr = fm.sample_parquet(feat_all, FEATS, {split_col: "train"}, rate, seed)
            va = fm.sample_parquet(feat_all, FEATS, {split_col: "valid"}, rate, seed)
            cats_by_seed[seed] = mf.learn_categories(tr)
            models[seed] = fit(tr, va, cats_by_seed[seed], params, seed)
            rep.log(f"{split_col} seed {seed}: {len(tr):,} training rows, best iteration "
                    f"{models[seed].best_iteration_}, {time.time() - t1:,.0f} s")  # fmt: skip
            del tr, va
        def scorer_for(m: lgb.LGBMClassifier, c: dict):
            return lambda b: m.predict_proba(mf.to_lgbm_frame(b, FEATS, c))[:, 1]

        scorers = {str(s): (FEATS, scorer_for(models[s], cats_by_seed[s])) for s in models}
        sc = {blk: mf.score_parquet(feat_all, [TARGET], scorers, mcfg["score_batch_size"], where={split_col: blk})
              for blk in ("valid", "test")}  # fmt: skip
        for blk in sc:
            sc[blk]["score_ensemble"] = sc[blk][[f"score_{s}" for s in models]].mean(axis=1)
        rows = []
        for name in [str(s) for s in models] + ["ensemble"]:
            yv, sv = sc["valid"][TARGET].to_numpy(), sc["valid"][f"score_{name}"].to_numpy()
            yt, st = sc["test"][TARGET].to_numpy(), sc["test"][f"score_{name}"].to_numpy()
            r_star, _ = best_rate_by_f1(yv, sv, ALERT_RATES)
            rows.append({"seed": name, "valid_pr_auc": average_precision_score(yv, sv),
                         "test_pr_auc": average_precision_score(yt, st), "alert_rate": r_star,
                         "test_f1": f1_at_alert_rate(yt, st, r_star)})  # fmt: skip
        res = pd.DataFrame(rows).set_index("seed")
        rep.log(f"{label}:")
        rep.log(fmt(res))
        single = res.drop(index="ensemble")
        rep.log(f"-> 5 seeds: test PR-AUC {single['test_pr_auc'].mean():.4f} +/- {single['test_pr_auc'].std():.4f}, "
                f"test F1 {100 * single['test_f1'].mean():.2f} % +/- {100 * single['test_f1'].std():.2f}; "
                f"ensemble of the 5: PR-AUC {res.loc['ensemble', 'test_pr_auc']:.4f}, "
                f"F1 {100 * res.loc['ensemble', 'test_f1']:.2f} %")  # fmt: skip
        if split_col == "block":
            s = fcfg["final_seed"]
            final_bundle = {
                "model": models[s],
                "categories": cats_by_seed[s],
                "alert_rate": res.loc[str(s), "alert_rate"],
            }
    rep.log("IBM paper, HI-Medium, test F1 (4 seeds, their split): GFP + XGBoost 65.7 %, PNA 59.7 %, GIN 42.3 %")

    # -------------------------------------------------------------------------------------------- 2. calibration
    rep.section("2. Calibration of the final model (seed 42, our split)")
    model, cats, alert_rate = final_bundle["model"], final_bundle["categories"], float(final_bundle["alert_rate"])
    ev = str(interim / "lgbm_eval.parquet")
    scorer = {"final": (FEATS, lambda b: model.predict_proba(mf.to_lgbm_frame(b, FEATS, cats))[:, 1])}
    va = mf.score_parquet(ev, ["tx_id"], scorer, mcfg["score_batch_size"], where={"block": "valid"})
    te = mf.score_parquet(ev, ["tx_id"], scorer, mcfg["score_batch_size"], where={"block": "test"})
    labels = ds.dataset(str(interim / "aml_all_base.parquet"), format="parquet").to_table(
        columns=["tx_id", TARGET], filter=ds.field("block").isin(["valid", "test"])).to_pandas()  # fmt: skip
    va = va.merge(labels, on="tx_id", validate="one_to_one")
    te = te.merge(labels, on="tx_id", validate="one_to_one")
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(va["score_final"], va[TARGET])
    variants = {"raw (trained on 5 % of negatives)": te["score_final"].to_numpy(),
                "prior correction (odds x 0.05)": mf.correct_probability(te["score_final"].to_numpy(), rate),
                "isotonic on full validation": iso.predict(te["score_final"].to_numpy())}  # fmt: skip
    y = te[TARGET].to_numpy()
    rows = []
    for name, p in variants.items():
        rows.append({"method": name, "mean_predicted": p.mean(), "brier": fm.brier(y, p),
                     "log_loss": log_loss(y, np.clip(p, 1e-7, 1 - 1e-7)), "ece": fm.expected_calibration_error(y, p),
                     "pr_auc": average_precision_score(y, p)})  # fmt: skip
    rep.log(f"test base rate {y.mean():.5f}")
    rep.log(fmt(pd.DataFrame(rows).set_index("method")))
    for name, p in variants.items():
        rep.log(f"calibration table, {name}:")
        rep.log(fmt(fm.calibration_table(y, p)))
    fig, ax = plt.subplots(figsize=(6, 5))
    for (name, p), c in zip(variants.items(), ("#8C8C8C", "#DD8452", "#4C72B0"), strict=True):
        t = fm.calibration_table(y, p)
        ax.plot(t["mean_predicted"], t["observed_rate"], "o-", color=c, label=name)
    ax.plot([0, 1], [0, 1], "--", color="#333", lw=0.8, label="perfect calibration")
    ax.set_xscale("symlog", linthresh=0.001)
    ax.set_yscale("symlog", linthresh=0.001)
    ax.set_xlabel("mean predicted probability (bin)")
    ax.set_ylabel("observed laundering rate")
    ax.set_title("HI-Medium test: calibration of the final LightGBM")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(repo_path(FIG_DIR) / "p2b_06m_calibration.png", dpi=130)
    plt.close(fig)

    # -------------------------------------------------------------------------------------------- 3. SHAP
    rep.section("3. Explanations of the test alerts (TreeSHAP, from LightGBM)")
    cutoff = float(np.quantile(va["score_final"], 1 - alert_rate))  # score threshold that flags alert_rate on valid
    k = max(1, int(np.floor(alert_rate * len(te))))
    alert_ids = te.sort_values("score_final", ascending=False, kind="stable")["tx_id"].head(k).to_numpy()
    rep.log(
        f"alert rate chosen on validation: {alert_rate:.2%} -> {k:,} test alerts; validation score cut-off "
        f"{cutoff:.4f}; precision of the alerts "
        f"{precision_at_alert_rate(y, te['score_final'].to_numpy(), alert_rate):.1%}"
    )
    feats_alerts = ds.dataset(ev, format="parquet", partitioning="hive").to_table(
        columns=["tx_id", *FEATS], filter=ds.field("tx_id").isin(alert_ids.tolist())).to_pandas()  # fmt: skip
    X = mf.to_lgbm_frame(feats_alerts, FEATS, cats)
    contrib = model.predict(X, pred_contrib=True)  # one column per feature + base value, in log-odds
    details = ds.dataset(str(interim / "aml_all_base.parquet"), format="parquet").to_table(
        columns=DETAILS, filter=ds.field("tx_id").isin(alert_ids.tolist())).to_pandas()  # fmt: skip
    alerts = feats_alerts[["tx_id"]].merge(details, on="tx_id", validate="one_to_one")
    alerts = alerts.merge(te[["tx_id", "score_final"]], on="tx_id", validate="one_to_one")
    alerts["probability"] = iso.predict(alerts["score_final"].to_numpy())
    alerts["reasons"] = fm.top_reasons(contrib, FEATS, feats_alerts, fcfg["top_reasons"])
    c = pd.DataFrame(contrib[:, : len(FEATS)], columns=FEATS)
    glob = c.abs().mean().sort_values(ascending=False)
    lab = alerts[TARGET].to_numpy() == 1
    rep.log("mean |SHAP| over the test alerts (log-odds), top 15, and mean SHAP for true vs false alerts:")
    rep.log(fmt(pd.DataFrame({"mean_abs": glob, "mean_true_alerts": c[lab].mean(), "mean_false_alerts": c[~lab].mean()})
                .loc[glob.index[:15]]))  # fmt: skip
    fig, ax = plt.subplots(figsize=(7, 5))
    top = glob.head(15)[::-1]
    colors = ["#DD8452" if f in mf.ARTEFACTS else "#55A868" if f in mf.GRAPH else "#4C72B0" for f in top.index]
    ax.barh(top.index, top.to_numpy(), color=colors)
    ax.set_xlabel("mean |SHAP value| over test alerts (log-odds)")
    ax.set_title("Why the final model raises its alerts (top 15)")
    fig.tight_layout()
    fig.savefig(repo_path(FIG_DIR) / "p2b_06m_shap.png", dpi=130)
    plt.close(fig)
    examples = [("true alert, documented pattern", lab & alerts["attempt_id"].ge(0).to_numpy()),
                ("true alert, no documented pattern", lab & alerts["attempt_id"].lt(0).to_numpy()),
                ("false alert", ~lab)]  # fmt: skip
    for title, m in examples:
        if m.any():
            r = alerts[m].sort_values("score_final", ascending=False).iloc[0]
            rep.log(
                f"example - {title}: tx {r['tx_id']}, {r['from_key']} -> {r['to_key']}, {r['amount_usd']:,.0f} USD, "
                f"{r['payment_format']}, probability {r['probability']:.3f}, pattern {r['pattern_type']}"
            )
            for reason in json.loads(r["reasons"]):
                rep.log(f"    + {reason['feature']} = {reason['value']} (contribution {reason['contribution']:+.3f})")

    # -------------------------------------------------------------------------------------------- 4. outputs
    rep.section("4. Alert file and model bundle")
    out = alerts.rename(columns={TARGET: "eval_is_laundering", "attempt_id": "eval_attempt_id",
                                 "pattern_type": "eval_pattern_type"})  # fmt: skip
    out.to_parquet(interim / "alerts_test.parquet", index=False)
    rep.log(f"{len(out):,} alerts -> alerts_test.parquet (columns eval_* are the truth, for EVALUATING the agent "
            f"only: the agent must never see them)")  # fmt: skip
    bundle = {"model": model, "categories": cats, "features": FEATS, "calibrator": iso, "alert_rate": alert_rate,
              "score_cutoff": cutoff, "neg_sample_rate": rate}  # fmt: skip
    joblib.dump(bundle, interim / "models" / "p2b_06_final.joblib")
    rep.log(f"run time: {time.time() - t0:,.0f} s")
    rep.save()


if __name__ == "__main__":
    main()
