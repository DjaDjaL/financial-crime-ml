"""Project 2A, step 8: package the decision chain, register it in MLflow, serve it, monitor drift and latency.

Run from the repository root:
    uv sync --extra dev --extra serving
    uv run python scripts/p2a_08_serve_and_monitor.py
Reads:   data/interim/ieee_clean.parquet, data/interim/lgbm_final.txt, configs/split.yaml, configs/costs.yaml
Writes:  reports/p2a_08_serve_and_monitor.txt
         data/models/fraud_scorer/            booster.txt + scorer_config.json (the scorer, plain files)
         data/models/fraud_scorer_mlflow/     the same scorer as an MLflow model folder (used by the Docker image)
         data/models/example_request.json     3 test payments, to try the API by hand
         mlflow.db + mlruns/                  MLflow runs and registry (git-ignored); see them with
                                              uv run mlflow ui --backend-store-uri sqlite:///mlflow.db

Protocol
--------
Second run (after the first report): the single review threshold learned on validation sent 1.2 % of test payments
to review (1.9 % on the busiest day), above the 1 % capacity, so a 7-day ROLLING threshold is added and compared;
reasons are computed only for payments sent to review or blocked, and LightGBM is fed a numpy matrix (latency).

Nothing is re-learned on test. The model is LightGBM A (step 4); Platt scaling, the blocking floor and the new online
review threshold are learned on validation exactly as in steps 5-6 (same functions, same data, same results). Test
is used to (1) compare the online rule with the daily-capacity rule of step 6, (2) play the role of "production"
for drift monitoring, week by week, with labels treated as arriving late.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fincrime.common.config import repo_path
from fincrime.common.report import TextReport
from fincrime.common.split import TemporalSplit
from fincrime.common.stats import cluster_bootstrap
from fincrime.fraud.calibration import Calibrator, calibration_metrics, choose_calibrator
from fincrime.fraud.data import AMOUNT_COL, ID_COL, TARGET
from fincrime.fraud.decision import ACTION_NAMES, BLOCK, REVIEW, Costs, choose_block_floor, decide, realised_cost
from fincrime.fraud.models import CATEGORICAL, LGB_PARAMS, feature_sets, learn_categories, model_frame
from fincrime.serving.monitoring import daily_operations, drift_table, psi_column
from fincrime.serving.scorer import (
    FraudScorer,
    ScorerConfig,
    apply_daily_cap,
    choose_saving_threshold,
    online_actions,
    platt_transform,
    rolling_thresholds,
    saving_of_review,
)
from fincrime.serving.simulator import batch_throughput, replay_latency

INPUT = "data/interim/ieee_clean.parquet"
MODEL = "data/interim/lgbm_final.txt"
SCORER_DIR = "data/models/fraud_scorer"
MLFLOW_DIR = "data/models/fraud_scorer_mlflow"
EXAMPLE = "data/models/example_request.json"
N_BOOT = 300


def show(rep: TextReport, table: pd.DataFrame, digits: int = 3) -> None:
    for line in table.to_string(float_format=lambda v: f"{v:,.{digits}f}").splitlines():
        rep.log("  " + line)


def main() -> None:
    rep = TextReport("p2a_08_serve_and_monitor")
    t0 = time.time()
    import lightgbm as lgb

    df = pd.read_parquet(repo_path(INPUT))
    train, valid, test = TemporalSplit.from_yaml().split(df)
    cols = feature_sets()["A"]
    cat_dtypes = learn_categories(train, CATEGORICAL)
    booster = lgb.Booster(model_file=str(repo_path(MODEL)))
    x_va, x_te = model_frame(valid, cols, cat_dtypes), model_frame(test, cols, cat_dtypes)
    s_va, s_te = booster.predict(x_va), booster.predict(x_te)
    y_va, y_te = valid[TARGET].to_numpy(), test[TARGET].to_numpy()
    amt_va, amt_te = valid[AMOUNT_COL].to_numpy(), test[AMOUNT_COL].to_numpy()
    day_va, day_te = valid["day"].to_numpy(), test["day"].to_numpy()
    costs = Costs.from_yaml()

    # ============================================================================================ 1
    rep.section("1. Parameters learned on validation (same functions as steps 5-6)")
    chosen, _, p_va_oof = choose_calibrator(s_va, y_va, day_va)
    if chosen == "isotonic":
        raise RuntimeError("step 5 chose isotonic; the scorer stores Platt parameters only (2 numbers)")
    platt = Calibrator(chosen).fit(s_va, y_va)
    # Platt stores two numbers; "none" is the same formula with a = 1, b = 0 (logit then sigmoid = identity)
    a, b = (float(platt.model_.coef_[0, 0]), float(platt.model_.intercept_[0])) if chosen == "platt" else (1.0, 0.0)
    p_te = platt_transform(s_te, a, b)
    rep.log(f"calibrator: {chosen}, p = 1 / (1 + exp(-({a:.4f} x logit(score) + {b:.4f})))")
    rep.log(f"check: same probabilities as step 5 on test (max gap {np.abs(p_te - platt.transform(s_te)).max():.1e}); "
            f"test ECE {calibration_metrics(y_te, p_te)['ece']:.4f}")
    floor, _ = choose_block_floor(p_va_oof, y_va, amt_va, day_va, costs)
    threshold = choose_saving_threshold(p_va_oof, amt_va, costs, floor)
    rep.log(f"blocking floor (step 6e): {floor}")
    rep.log(f"online review rule: review when the saving of a review is >= {threshold:.2f} $ "
            f"(about {100 * costs.daily_review_capacity_share:.0f} % of validation payments pass it)")

    # ============================================================================================ 2
    rep.section("2. Online review rules vs the daily-capacity rule of step 6 (test, measured once)")
    rep.log("daily capacity: sorts the whole day (needs the future, impossible live) - the reference;")
    rep.log("fixed threshold: one saving threshold learned on validation (first run of step 8);")
    rep.log("rolling threshold: each day, the threshold that 1 % of the previous 7 days' payments passed (no label "
            "needed, history = validation then test days)")
    rep.log("rolling threshold + live cap: same, and the day's reviews stop once 1 % of the recent daily volume is "
            "reached (in time order); the payments over quota get accept or block")
    p_va = platt_transform(s_va, a, b)
    sav_hist = np.r_[saving_of_review(p_va, amt_va, costs, floor), saving_of_review(p_te, amt_te, costs, floor)]
    day_hist = np.r_[day_va, day_te]
    thr_by_day = rolling_thresholds(sav_hist, day_hist, np.unique(day_te), costs.daily_review_capacity_share)
    thr_row = np.array([thr_by_day[int(d)] for d in day_te])
    sav_te = saving_of_review(p_te, amt_te, costs, floor)
    a_rolling = online_actions(p_te, amt_te, costs, floor, saving_threshold=np.inf)
    a_rolling[(sav_te > 0) & (sav_te >= thr_row)] = REVIEW
    a_daily = decide(p_te, amt_te, day_te, costs, block_floor=floor)
    a_online = online_actions(p_te, amt_te, costs, floor, threshold)
    # rolling threshold + live counter: cap of the day = 1 % of the mean daily volume of the previous 7 days
    vol = pd.Series(day_hist).value_counts().sort_index()
    cap = {int(d): costs.daily_review_capacity_share * vol[vol.index < d].tail(7).mean() for d in np.unique(day_te)}
    kept = apply_daily_cap(a_rolling == REVIEW, day_te, test["TransactionDT"].to_numpy(), cap)
    a_capped = a_rolling.copy()
    a_capped[(a_rolling == REVIEW) & ~kept] = online_actions(p_te, amt_te, costs, floor, np.inf)[
        (a_rolling == REVIEW) & ~kept]  # over quota: best action without review
    rows = {}
    policies = (("daily capacity (step 6e)", a_daily), ("fixed threshold (validation)", a_online),
                ("rolling 7-day threshold", a_rolling), ("rolling threshold + live cap", a_capped))
    for name, act in policies:
        per_day = pd.Series(act == REVIEW).groupby(day_te).mean()
        rows[name] = {"total_cost_k$": realised_cost(y_te, amt_te, act, costs).sum() / 1000,
                      "reviews": int((act == REVIEW).sum()), "review_share_mean_%": 100 * per_day.mean(),
                      "review_share_max_day_%": 100 * per_day.max(), "blocks": int((act == BLOCK).sum()),
                      "good_blocked": int(((act == BLOCK) & (y_te == 0)).sum()),
                      "frauds_stopped": int(((act != 0) & (y_te == 1)).sum()),
                      "review_hit_rate_%": 100 * y_te[act == REVIEW].mean()}
    show(rep, pd.DataFrame(rows).T, 2)
    rep.log(f"rolling threshold over the test month: {min(thr_by_day.values()):.1f} to {max(thr_by_day.values()):.1f} $"
            f" (fixed one: {threshold:.1f} $)")
    for name, act in policies[1:]:
        diff = realised_cost(y_te, amt_te, act, costs) - realised_cost(y_te, amt_te, a_daily, costs)
        boot = cluster_bootstrap(test["uid"].to_numpy(), lambda idx, d=diff: float(d[idx].sum()), n_boot=N_BOOT)
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        rep.log(f"cost difference {name} - daily capacity, k$: {diff.sum() / 1000:+.1f} [{lo / 1000:+.1f}, "
                f"{hi / 1000:+.1f}]; same action for {100 * (act == a_daily).mean():.2f} % of payments")
    rep.log("note: a policy that reviews MORE payments than the capacity is cheaper on paper but not feasible; "
            "compare costs only between rules that respect the capacity.")

    # ============================================================================================ 3
    rep.section("3. The scorer as one object (booster + calibration + decision + reasons)")
    config = ScorerConfig(
        columns=cols, categories={c: list(d.categories) for c, d in cat_dtypes.items()}, platt_a=a, platt_b=b,
        costs=asdict(costs), block_floor=floor, review_saving_threshold=threshold,
        info={"model": "LightGBM feature set A (step 4)", "trees": str(booster.num_trees()),
              "train_days": "1-120", "calibration_days": "124-150"})
    scorer = FraudScorer(booster, config)
    scorer.save(repo_path(SCORER_DIR))
    reloaded = FraudScorer.load(repo_path(SCORER_DIR))
    sample = test.iloc[:2000]
    out = reloaded.score(sample, with_reasons=False)
    rep.log(f"saved to {SCORER_DIR} (booster.txt + scorer_config.json) and reloaded")
    x_s = reloaded.inputs(sample)
    gap_np = np.abs(reloaded.booster.predict(reloaded.numeric_inputs(x_s)) - reloaded.booster.predict(x_s)).max()
    rep.log(f"check: numpy fast path vs LightGBM's pandas path, max score gap {gap_np:.1e}")
    rep.log(f"check on 2,000 test payments: max |p - p of section 1| = "
            f"{np.abs(out['p_fraud'].to_numpy() - p_te[:2000]).max():.1e}; same actions: "
            f"{(out['action'].to_numpy() == np.array([ACTION_NAMES[int(v)] for v in a_online[:2000]])).mean():.0%}")
    example = test.loc[test[TARGET] == 1].iloc[:1]
    one = reloaded.score(example, reasons_for_alerts_only=False)
    r = one.iloc[0]
    rep.log(f"example (a test fraud, TransactionID {int(example[ID_COL].iloc[0])}, "
            f"{example[AMOUNT_COL].iloc[0]:.2f} $): p = {r['p_fraud']:.3f}, action {r['action']}, reasons:")
    for reason in r["reasons"]:
        rep.log(f"    {reason['feature']:<18} value {str(reason['value'])[:14]:<14} contribution "
                f"{reason['contribution']:+.3f}")
    payload = {"payments": [{"TransactionID": int(row[ID_COL]),
                             "fields": {c: (None if pd.isna(row[c]) else (row[c].item() if hasattr(row[c], "item")
                                                                          else row[c])) for c in cols + [AMOUNT_COL]
                                        if c in row.index}}
                            for _, row in test.iloc[:3].iterrows()]}
    with open(repo_path(EXAMPLE), "w", encoding="utf-8") as f:
        json.dump(payload, f)
    rep.log(f"example request with 3 test payments written to {EXAMPLE}")

    # ============================================================================================ 4
    rep.section("4. MLflow: run, registry, reload")
    try:
        from fincrime.serving import mlflow_model
    except ImportError as exc:
        rep.log(f"MLflow not available ({exc}); install with uv sync. Skipped.")
    else:
        params = {**{f"lgb_{k}": v for k, v in LGB_PARAMS.items()}, "feature_set": "A", "n_columns": len(cols),
                  "trees": booster.num_trees(), "calibrator": chosen, "block_floor": floor,
                  "review_saving_threshold": round(threshold, 4),
                  **{f"cost_{k}": v for k, v in asdict(costs).items()}}
        metrics = {"test_pr_auc": float(average_precision_score(y_te, p_te)),
                   "test_ece": calibration_metrics(y_te, p_te)["ece"],
                   "test_cost_k_usd": float(realised_cost(y_te, amt_te, a_online, costs).sum() / 1000),
                   "test_good_blocked": float(((a_online == BLOCK) & (y_te == 0)).sum())}
        reports = [str(repo_path(f"reports/{n}.txt")) for n in ("p2a_04_lightgbm", "p2a_05_calibration_decision_shap")]
        run_id, version = mlflow_model.log_and_register(
            str(repo_path(SCORER_DIR)), params, metrics, [p for p in reports if os.path.exists(p)])
        rep.log(f"run {run_id} logged ({len(params)} parameters, {len(metrics)} metrics); registered as "
                f"'{mlflow_model.MODEL_NAME}' version {version}, alias 'champion'")
        mlflow_model.save_local_copy(str(repo_path(SCORER_DIR)), str(repo_path(MLFLOW_DIR)))
        rep.log(f"MLflow copy for Docker saved to {MLFLOW_DIR}")
        model = mlflow_model.load(f"models:/{mlflow_model.MODEL_NAME}@champion")
        back = model.predict(test.iloc[:200])
        rep.log(f"reloaded from the registry (models:/{mlflow_model.MODEL_NAME}@champion): max |p - direct scorer| = "
                f"{np.abs(back['p_fraud'].to_numpy() - p_te[:200]).max():.1e} on 200 test payments")

    # ============================================================================================ 5
    rep.section("5. Drift monitoring: inputs (PSI, training sample as reference)")
    ref = train.sample(n=min(50_000, len(train)), random_state=0)
    for label, cur in (("validation", valid), ("test", test)):
        table = drift_table(ref, cur, cols)
        counts = table["level"].value_counts().reindex(["stable", "moderate", "major"]).fillna(0).astype(int)
        rep.log(f"train -> {label}: {counts['stable']} stable, {counts['moderate']} moderate, "
                f"{counts['major']} major (of {len(cols)} columns)")
        if label == "test":
            rep.log("15 columns with the largest PSI (train -> test):")
            show(rep, table.head(15), 3)
            top = table.head(15).index
            gain = pd.Series(booster.feature_importance(importance_type="gain"), index=booster.feature_name())
            rank = gain.rank(ascending=False)
            rep.log("their rank in the model's gain importance (1 = most used): "
                    + ", ".join(f"{c} {int(rank.get(c, 0))}" for c in top))

    rep.section("6. Drift monitoring: outputs and lagged performance, week by week on test")
    x_ref = model_frame(ref, cols, cat_dtypes)
    p_ref = platt_transform(booster.predict(x_ref), a, b)
    week = np.minimum((day_te - day_te.min()) // 7, 3)  # 4 weeks; the last one absorbs the 29th day
    rows = {}
    for w in range(4):
        m = week == w
        act = a_online[m]
        rows[f"week {w + 1} (days {day_te[m].min()}-{day_te[m].max()})"] = {
            "payments": int(m.sum()), "psi_p_vs_train": psi_column(pd.Series(p_ref), pd.Series(p_te[m])),
            "mean_p_%": 100 * p_te[m].mean(), "review_%": 100 * (act == REVIEW).mean(),
            "block_%": 100 * (act == BLOCK).mean(), "fraud_rate_%": 100 * y_te[m].mean(),
            "pr_auc": average_precision_score(y_te[m], p_te[m]),
            "review_precision": y_te[m][act == REVIEW].mean() if (act == REVIEW).any() else np.nan,
            "good_blocked": int(((act == BLOCK) & (y_te[m] == 0)).sum())}
    rep.log("columns up to block_% need no label (available the same day); fraud_rate_% and after need the labels,")
    rep.log("which arrive weeks later (chargebacks): in production they are filled in with a delay.")
    show(rep, pd.DataFrame(rows).T, 3)
    ops = daily_operations(day_te, np.array([ACTION_NAMES[int(v)] for v in a_online]), p_te)
    rep.log(f"daily view (no label): review share {100 * ops['review_share'].min():.2f} % to "
            f"{100 * ops['review_share'].max():.2f} % depending on the day; block share "
            f"{100 * ops['block_share'].min():.2f} % to {100 * ops['block_share'].max():.2f} %")

    # ============================================================================================ 7
    rep.section("7. Latency (this computer, in-process, then through the HTTP API)")
    replay = test.iloc[:300]
    lat = {"reasons for every payment": replay_latency(lambda d: reloaded.score(d, reasons_for_alerts_only=False),
                                                       replay),
           "reasons for review / block only (default)": replay_latency(reloaded.score, replay),
           "no reasons": replay_latency(lambda d: reloaded.score(d, with_reasons=False), replay)}
    rep.log("one payment at a time, 300 test payments in time order:")
    for name, r in lat.items():
        rep.log(f"  {name:<42} p50 {r['p50_ms']:6.1f} ms   p95 {r['p95_ms']:6.1f} ms   max {r['max_ms']:6.1f} ms")
    rep.log(f"batch of 10,000 payments without reasons: "
            f"{batch_throughput(lambda d: reloaded.score(d, with_reasons=False), test.iloc[:10_000]):,.0f} payments/s")
    try:
        from fastapi.testclient import TestClient

        from fincrime.serving import api
    except ImportError as exc:
        rep.log(f"FastAPI not installed ({exc}): uv sync --extra serving. API check skipped.")
    else:
        os.environ["MODEL_URI"] = str(repo_path(SCORER_DIR))
        with TestClient(api.app) as client:
            rep.log(f"GET /health -> {client.get('/health').json()}")
            times = []
            for i in range(100):
                body = {"payments": [{"TransactionID": payload["payments"][i % 3]["TransactionID"],
                                      "fields": payload["payments"][i % 3]["fields"]}]}
                start = time.perf_counter()
                resp = client.post("/score", json=body)
                times.append(1000 * (time.perf_counter() - start))
            res = resp.json()["results"][0]
            rep.log(f"POST /score, 100 calls of one payment: p50 {np.percentile(times, 50):.1f} ms, p95 "
                    f"{np.percentile(times, 95):.1f} ms (HTTP + JSON validation + scoring + reasons)")
            rep.log(f"last answer: TransactionID {res['TransactionID']}, p_fraud {res['p_fraud']:.3f}, action "
                    f"{res['action']}, {len(res['reasons'])} reasons, summary {resp.json()['summary']}")

    rep.log("")
    rep.log(f"lightgbm {lgb.__version__}; run time {(time.time() - t0) / 60:.1f} min")
    rep.save()


if __name__ == "__main__":
    main()
