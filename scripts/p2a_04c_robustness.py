"""Project 2A, step 4c: how robust are the conclusions? Time-based cross-validation and buffer sensitivity.

Run from the repository root (after step 4):
    uv run python scripts/p2a_04c_robustness.py
Reads:   data/interim/ieee_clean.parquet, configs/split.yaml
Writes:  reports/p2a_04c_robustness.txt

1. Expanding-window cross-validation (step-1 document, B4): three cut-offs, the training window always starts on
   day 1 and grows; each fold keeps a 3-day buffer before its validation month:
       fold 1: train days 1-60,  validate 64-90
       fold 2: train days 1-90,  validate 94-120
       fold 3: train days 1-120, validate 124-150 (= the official validation block)
   For each fold: the step-2 logistic regression and LightGBM (feature set given by --lgbm-set, default B). The test
   block (days 154-182) is never touched. Question answered: is the gap between LightGBM and the logistic regression
   stable across periods, or specific to one month?
2. Buffer sensitivity (step-2 document, C1c): validation fixed on days 124-150, training ends 0, 3, 7, 14 or 30 days
   before it. Model: logistic + behaviour (fast). Question answered: does a longer buffer change the validation
   score, overall or on the "known with fraud" customers that label contamination affects?
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from fincrime.common.config import repo_path
from fincrime.common.report import TextReport
from fincrime.fraud.baselines import add_model_inputs, make_logistic
from fincrime.fraud.data import TARGET
from fincrime.fraud.evaluation import SEGMENTS, customer_segment, metrics_by_segment, metrics_table
from fincrime.fraud.features import behaviour_feature_names, build_behaviour_features
from fincrime.fraud.models import CATEGORICAL, feature_sets, learn_categories, model_frame, predict, train_lgbm

INPUT = "data/interim/ieee_clean.parquet"
FOLDS = [((1, 60), (64, 90)), ((1, 90), (94, 120)), ((1, 120), (124, 150))]
BUFFERS = [0, 3, 7, 14, 30]
VALID = (124, 150)


def show(rep: TextReport, table: pd.DataFrame, digits: int = 3) -> None:
    for line in table.to_string(float_format=lambda v: f"{v:.{digits}f}").splitlines():
        rep.log("  " + line)


def days(df: pd.DataFrame, first: int, last: int) -> pd.DataFrame:
    return df[df["day"].between(first, last)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lgbm-set", default="B", choices=["A", "B"], help="feature set chosen in step 4")
    args = parser.parse_args()
    rep = TextReport("p2a_04c_robustness")
    t0 = time.time()
    df = pd.read_parquet(repo_path(INPUT))
    df = add_model_inputs(pd.concat([df, build_behaviour_features(df)], axis=1))
    novelty = ["uid_new_email", "uid_new_device"]
    heavy = [c for c in behaviour_feature_names() if c not in novelty]

    # ------------------------------------------------------------------------------------------------ 1
    rep.section(f"1. Expanding-window cross-validation: logistic (step 2) vs LightGBM {args.lgbm_set}")
    cols = feature_sets()[args.lgbm_set]
    rows = {}
    for i, ((a, b), (c, d)) in enumerate(FOLDS, start=1):
        tr, va = days(df, a, b), days(df, c, d)
        y_tr, y_va = tr[TARGET].to_numpy(), va[TARGET].to_numpy()
        logit = make_logistic().fit(tr, y_tr)
        s_log = logit.predict_proba(va)[:, 1]
        cats = learn_categories(tr, CATEGORICAL)  # categories learned on THIS fold's training window
        booster, secs = train_lgbm(model_frame(tr, cols, cats), y_tr, model_frame(va, cols, cats), y_va)
        s_lgb = predict(booster, model_frame(va, cols, cats))
        m = metrics_table(y_va, {"logistic": s_log, "lgbm": s_lgb})
        rows[f"fold {i}: train {a}-{b}, valid {c}-{d}"] = {
            "train_rows": len(tr), "valid_base_rate": y_va.mean(),
            "logistic_pr_auc": m.loc["logistic", "pr_auc"], "lgbm_pr_auc": m.loc["lgbm", "pr_auc"],
            "gap": m.loc["lgbm", "pr_auc"] - m.loc["logistic", "pr_auc"], "lgbm_trees": booster.best_iteration,
        }
        rep.log(f"fold {i} done (LightGBM {secs / 60:.1f} min)")
    table = pd.DataFrame(rows).T
    show(rep, table.astype({"train_rows": int, "lgbm_trees": int}))
    rep.log(f"gap LightGBM - logistic: mean {table['gap'].mean():+.3f}, min {table['gap'].min():+.3f}, "
            f"max {table['gap'].max():+.3f}")
    rep.log("note: each fold's validation month also chose the number of trees (slightly optimistic, as in step 4)")

    # ------------------------------------------------------------------------------------------------ 2
    rep.section("2. Buffer sensitivity: validation fixed on days 124-150, logistic + behaviour")
    va = days(df, *VALID)
    y_va = va[TARGET].to_numpy()
    rows = {}
    for gap in BUFFERS:
        tr = days(df, 1, VALID[0] - 1 - gap)
        pipe = make_logistic(extra_heavy=heavy, extra_plain=novelty + ["uid_partial"]).fit(tr, tr[TARGET])
        s = pipe.predict_proba(va)[:, 1]
        seg = customer_segment(va, tr)
        by_seg = metrics_by_segment(y_va, s, seg)
        row = {"train_last_day": VALID[0] - 1 - gap, "pr_auc": metrics_table(y_va, {"x": s}).iloc[0]["pr_auc"]}
        for name in SEGMENTS:
            row[f"share_{name}"] = float((seg == name).mean())
            row[f"pr_auc_{name}"] = by_seg.loc[name, "pr_auc"] if name in by_seg.index else np.nan
        rows[f"buffer {gap:>2} days"] = row
    show(rep, pd.DataFrame(rows).T.astype({"train_last_day": int}))
    rep.log(f"run time {(time.time() - t0) / 60:.1f} min")
    rep.save()


if __name__ == "__main__":
    main()
