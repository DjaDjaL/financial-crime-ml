"""Project 2A, step 4: LightGBM, chosen on validation, measured ONCE on test.

Run from the repository root:
    uv run python scripts/p2a_04_lightgbm.py
Reads:   data/interim/ieee_clean.parquet (step 1), data/interim/p2a_02_scores.parquet (step-2 test scores),
         configs/split.yaml
Writes:  reports/p2a_04_lightgbm.txt
         data/interim/ieee_behaviour.parquet   (behavioural features, recomputed with the step-4 corrections)
         data/interim/p2a_04_scores.parquet    (validation and test scores of the chosen LightGBM)
         data/interim/lgbm_final.txt           (the trained model, LightGBM text format)

Protocol, fixed BEFORE seeing any result
----------------------------------------
1. Three feature sets (fraud/models.py): A (payment only), B (A + behaviour), C (B + customer identifiers).
2. Each is trained on train, with the number of trees chosen by early stopping on validation.
3. Choice between A and B on VALIDATION: B is kept if its paired PR-AUC gain over A has a 95 % interval above 0,
   otherwise A (simpler). C is never chosen (a production model must not recognise customers); it only measures
   memorisation, by segment.
4. The chosen model is scored ONCE on test, next to the step-2 references (same test rows), with paired intervals.
Note: the validation scores of section 2 are slightly optimistic for every set, because the same validation block
chose the number of trees. The comparison between sets stays fair (same bias for all); the unbiased number is test.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from fincrime.common.config import repo_path
from fincrime.common.metrics import precision_at_alert_rate, recall_at_alert_rate
from fincrime.common.report import TextReport
from fincrime.common.split import TemporalSplit
from fincrime.fraud.data import ID_COL, TARGET
from fincrime.fraud.evaluation import (
    customer_segment,
    difference_interval,
    metric_interval,
    metrics_by_segment,
    metrics_table,
)
from fincrime.fraud.features import build_behaviour_features
from fincrime.fraud.models import (
    CATEGORICAL,
    LGB_PARAMS,
    feature_sets,
    gain_importance,
    learn_categories,
    model_frame,
    predict,
    train_lgbm,
)

INPUT = "data/interim/ieee_clean.parquet"
STEP2_SCORES = "data/interim/p2a_02_scores.parquet"
BEHAVIOUR_OUT = "data/interim/ieee_behaviour.parquet"
SCORES_OUT = "data/interim/p2a_04_scores.parquet"
MODEL_OUT = "data/interim/lgbm_final.txt"


def pct(x: float) -> str:
    return f"{100 * x:.2f} %"


def show(rep: TextReport, table: pd.DataFrame, digits: int = 3) -> None:
    for line in table.to_string(float_format=lambda v: f"{v:.{digits}f}").splitlines():
        rep.log("  " + line)


def recall1(y: np.ndarray, s: np.ndarray) -> float:
    return recall_at_alert_rate(y, s, 0.01)


def precision1(y: np.ndarray, s: np.ndarray) -> float:
    return precision_at_alert_rate(y, s, 0.01)


def main() -> None:
    rep = TextReport("p2a_04_lightgbm")
    t0 = time.time()
    df = pd.read_parquet(repo_path(INPUT))
    split = TemporalSplit.from_yaml()

    # ------------------------------------------------------------------------------------------------ 0
    # Behavioural features recomputed with the step-4 corrections (novelty empty without history, geometric-mean
    # amount ratio). Past only, no labels (tests in tests/test_fraud_features.py).
    feats = build_behaviour_features(df)
    df = pd.concat([df, feats], axis=1)
    pd.concat([df[[ID_COL]], feats], axis=1).to_parquet(repo_path(BEHAVIOUR_OUT), index=False)
    train, valid, test = split.split(df)
    rep.log(f"loaded {INPUT}; behavioural features recomputed ({feats.shape[1]} columns) and saved to {BEHAVIOUR_OUT}")
    rep.log(f"train {len(train):,} | valid {len(valid):,} | test {len(test):,} rows")

    # ------------------------------------------------------------------------------------------------ 1
    rep.section("1. Small checks left open")
    # 1a. Does the D9 one-hour shift change at a date (daylight saving time)? Share of D9 rows with a 1 h shift, by
    # 10-day period over the WHOLE file (descriptive, no model choice depends on it).
    d9 = df.loc[df["D9"].notna(), ["D9", "hour", "day"]]
    shift = (d9["hour"].astype(int) - np.floor(d9["D9"].astype("float64") * 24 + 1e-6).astype(int)) % 24
    by_period = (shift == 1).groupby((d9["day"] - 1) // 10).mean()
    rep.log("1a. share of D9 rows where our hour = D9 x 24 + 1 h, by 10-day period:")
    rep.log("  " + " | ".join(f"d{10 * int(p) + 1}-{10 * int(p) + 10}: {100 * v:.0f}%" for p, v in by_period.items()))
    # 1b. Distinct values of the card / address codes (question from step 1), train block.
    counts = {c: train[c].nunique() for c in ["card1", "card2", "card3", "card5", "addr1", "addr2"]}
    rep.log("1b. distinct values on train: " + ", ".join(f"{c} {n:,}" for c, n in counts.items()))
    # 1c. The corrected novelty flags: fraud rate by value on train (compare with step 3).
    for col in ("uid_new_email", "uid_new_device"):
        v = train[col].map({0.0: "seen before", 1.0: "new"}).fillna("no value")
        rates = train.groupby(v)[TARGET].agg(["size", "mean"])
        parts = [f"{k} {int(r['size']):,} rows {pct(r['mean'])}" for k, r in rates.iterrows()]
        rep.log(f"1c. {col} (corrected): " + ", ".join(parts))

    # ------------------------------------------------------------------------------------------------ 2
    rep.section("2. Three feature sets, trained on train, early stopping on validation")
    sets = feature_sets()
    cat_dtypes = learn_categories(train, CATEGORICAL)
    y_tr, y_va, y_te = (part[TARGET].to_numpy() for part in (train, valid, test))
    rep.log("parameters: " + ", ".join(f"{k}={v}" for k, v in LGB_PARAMS.items() if k not in ("verbose",)))
    boosters, valid_scores = {}, {}
    for name, cols in sets.items():
        booster, secs = train_lgbm(
            model_frame(train, cols, cat_dtypes), y_tr, model_frame(valid, cols, cat_dtypes), y_va
        )
        boosters[name] = booster
        valid_scores[name] = predict(booster, model_frame(valid, cols, cat_dtypes))
        rep.log(f"set {name}: {len(cols)} columns, {booster.best_iteration} trees kept, trained in {secs / 60:.1f} min")
    rep.log("")
    rep.log(f"validation ({len(valid):,} rows, base rate {pct(y_va.mean())}):")
    show(rep, metrics_table(y_va, {f"LightGBM {k}": v for k, v in valid_scores.items()}))

    groups_va = valid["uid"].to_numpy()
    rep.log("")
    rep.log("paired gains on validation, 95 % interval (300 customer-bootstrap draws):")
    gains = {}
    for a_name, b_name in (("A", "B"), ("B", "C")):
        for label, metric in (("PR-AUC", None), ("recall@1%", recall1)):
            kwargs = {} if metric is None else {"metric": metric}
            d, lo, hi = difference_interval(y_va, valid_scores[a_name], valid_scores[b_name], groups_va, **kwargs)
            gains[(a_name, b_name, label)] = (d, lo, hi)
            rep.log(f"  {b_name} - {a_name}, {label:<10}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")

    seg_va = customer_segment(valid, train)
    rep.log("")
    rep.log("validation by customer segment (from train keys and labels only):")
    for name in sets:
        rep.log(f"LightGBM {name}:")
        show(rep, metrics_by_segment(y_va, valid_scores[name], seg_va))

    # ------------------------------------------------------------------------------------------------ 3
    _, lo_ab, _ = gains[("A", "B", "PR-AUC")]
    chosen = "B" if lo_ab > 0 else "A"
    rep.section(f"3. Choice (rule fixed in advance): set {chosen}")
    rep.log("B kept only if its paired PR-AUC gain over A is above 0 with 95 % confidence; C never kept.")
    rep.log(f"top 25 columns of LightGBM {chosen} by gain (share of total split gain):")
    for col, g in gain_importance(boosters[chosen]).head(25).items():
        rep.log(f"  {100 * g:5.1f} %  {col}")

    # ------------------------------------------------------------------------------------------------ 4
    rep.section(f"4. FINAL TEST, measured once: LightGBM {chosen} vs step-2 references")
    cols = sets[chosen]
    test_lgb = predict(boosters[chosen], model_frame(test, cols, cat_dtypes))
    ref = pd.read_parquet(repo_path(STEP2_SCORES))
    ref = ref[ref["block"] == "test"].set_index(ID_COL).loc[test[ID_COL].to_numpy()]
    scores = {
        "random": ref["random"].to_numpy(),
        "rules": ref["rules"].to_numpy(),
        "logistic": ref["logistic"].to_numpy(),
        f"LightGBM {chosen}": test_lgb,
    }
    groups_te = test["uid"].to_numpy()
    rep.log(f"test: {len(test):,} rows, {test['uid'].nunique():,} distinct customers, base rate {pct(y_te.mean())}")
    show(rep, metrics_table(y_te, scores))
    rep.log("")
    rep.log("95 % intervals on test (300 customer-bootstrap draws):")
    for name in ("logistic", f"LightGBM {chosen}"):
        lo_p, hi_p = metric_interval(y_te, scores[name], groups_te)
        lo_r, hi_r = metric_interval(y_te, scores[name], groups_te, metric=recall1)
        lo_q, hi_q = metric_interval(y_te, scores[name], groups_te, metric=precision1)
        rep.log(f"  {name:<11}: PR-AUC [{lo_p:.3f}, {hi_p:.3f}], recall@1% [{lo_r:.3f}, {hi_r:.3f}], "
                f"precision@1% [{lo_q:.3f}, {hi_q:.3f}]")
    for label, metric in (("PR-AUC", None), ("recall@1%", recall1)):
        kwargs = {} if metric is None else {"metric": metric}
        d, lo, hi = difference_interval(y_te, scores["logistic"], test_lgb, groups_te, **kwargs)
        rep.log(f"  paired gain LightGBM - logistic, {label:<10}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    k = int(np.floor(0.01 * len(test)))
    caught = int(y_te[np.argsort(-test_lgb, kind="stable")[:k]].sum())
    rep.log(f"  in concrete terms: of the top {k:,} alerts (1 %), {caught:,} are frauds, out of {int(y_te.sum()):,} "
            f"frauds in the test month")
    rep.log("  prototype (3 Dec, buggy known/new split, 1 V column in 10): LightGBM test PR-AUC 0.53")

    seg_te = customer_segment(test, train)
    rep.log("")
    rep.log("test by customer segment:")
    for name in ("logistic", f"LightGBM {chosen}"):
        rep.log(f"{name}:")
        show(rep, metrics_by_segment(y_te, scores[name], seg_te))

    week = np.minimum((test["day"].to_numpy() - split.test[0]) // 7, 3)
    rep.log("")
    rep.log("test PR-AUC by week (stability over time; week 4 includes the last day):")
    rows = {}
    for w in range(4):
        m = week == w
        rows[f"week {w + 1}"] = {
            "rows": int(m.sum()),
            "base_rate": y_te[m].mean(),
            "logistic": metrics_table(y_te[m], {"x": scores["logistic"][m]}).iloc[0]["pr_auc"],
            f"LightGBM {chosen}": metrics_table(y_te[m], {"x": test_lgb[m]}).iloc[0]["pr_auc"],
        }
    show(rep, pd.DataFrame(rows).T.astype({"rows": int}))

    # ------------------------------------------------------------------------------------------------ 5
    rep.section("5. Output")
    out = pd.concat(
        [
            pd.DataFrame({ID_COL: valid[ID_COL].to_numpy(), "block": "valid", "lgbm": valid_scores[chosen]}),
            pd.DataFrame({ID_COL: test[ID_COL].to_numpy(), "block": "test", "lgbm": test_lgb}),
        ]
    )
    out.to_parquet(repo_path(SCORES_OUT), index=False)
    repo_path(MODEL_OUT).parent.mkdir(parents=True, exist_ok=True)
    boosters[chosen].save_model(str(repo_path(MODEL_OUT)), num_iteration=boosters[chosen].best_iteration)
    rep.log(f"written {SCORES_OUT} ({len(out):,} rows) and {MODEL_OUT} (LightGBM {chosen})")
    rep.log(f"pandas {pd.__version__}; run time {(time.time() - t0) / 60:.1f} min")
    rep.save()


if __name__ == "__main__":
    main()
