"""Project 2A, step 3: three checks left open, behavioural features, and what they add to the logistic regression.

Run from the repository root:
    uv run python scripts/p2a_03_behaviour.py
Reads:   data/interim/ieee_clean.parquet (step 1), configs/split.yaml
Writes:  reports/p2a_03_behaviour.txt
         data/interim/ieee_behaviour.parquet   (TransactionID + the 16 behavioural features, for step 4)

From this step on, choices are made on the VALIDATION block only; the test block is kept for the final comparison
of step 4 (step-1 document, B1: looking at the test to choose would make the final number optimistic).

Sections
--------
1. Checks (from the step-1 and step-2 questions):
   1a. Re-derive D1 ourselves: is "day - D1" constant for a customer, more than for the other D columns?
   1b. Re-derive D9 ourselves: is D9 x 24 the hour of the day?
   1c. Is DeviceType ever missing when the identity row exists?
2. Behavioural features: build them (past only, no labels), describe them on train, fraud rate by bucket.
3. Logistic regression settings chosen on validation: C and min_frequency.
4. Logistic + behavioural features vs the step-2 logistic, on validation: overall, paired gain with interval,
   by customer segment.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from fincrime.common.config import repo_path
from fincrime.common.metrics import recall_at_alert_rate
from fincrime.common.report import TextReport
from fincrime.common.split import TemporalSplit
from fincrime.fraud.baselines import add_model_inputs, logistic_coefficients, make_logistic
from fincrime.fraud.data import ID_COL, TARGET
from fincrime.fraud.evaluation import (
    customer_segment,
    difference_interval,
    metric_interval,
    metrics_by_segment,
    metrics_table,
)
from fincrime.fraud.features import behaviour_feature_names, build_behaviour_features

INPUT = "data/interim/ieee_clean.parquet"
FEATURES_OUT = "data/interim/ieee_behaviour.parquet"


def pct(x: float) -> str:
    return f"{100 * x:.2f} %"


def show(rep: TextReport, table: pd.DataFrame, digits: int = 3) -> None:
    for line in table.to_string(float_format=lambda v: f"{v:.{digits}f}").splitlines():
        rep.log("  " + line)


def fraud_by_bucket(x: pd.Series, y: pd.Series, edges: list[float], labels: list[str]) -> pd.DataFrame:
    """Rows and fraud rate per bucket of x; missing values get their own bucket ("no value")."""
    bucket = pd.cut(x, bins=edges, labels=labels, right=False).astype("object").where(x.notna(), "no value")
    out = y.groupby(bucket, sort=False).agg(["size", "mean"])
    out.columns = ["rows", "fraud_rate"]
    return out.reindex([b for b in ["no value", *labels] if b in out.index])


def main() -> None:
    rep = TextReport("p2a_03_behaviour")
    t0 = time.time()
    df = pd.read_parquet(repo_path(INPUT))
    split = TemporalSplit.from_yaml()
    rep.log(f"loaded {INPUT}: {len(df):,} rows")

    # ------------------------------------------------------------------------------------------------ 1a
    # Community claim (winning team): D1 = days since the card relationship started, so "day - D1" (the start date)
    # is constant for one card. Our own test, without using D1 in the key: group train rows by a provisional key
    # card1 + addr1 + e-mail domain, keep groups seen on at least 2 different days, and for EVERY D column measure the
    # share of groups where the raw value is constant and where "day - D" is constant (exactly, or within 1 day to
    # allow for day boundaries). If D1 stands out on "day - D constant", we have re-derived the claim ourselves.
    rep.section("1a. Re-deriving D1: is 'day - D' constant within a provisional customer key? (train)")
    train0 = split.split(df)[0]
    comp = train0[train0["addr1"].notna() & train0["P_emaildomain"].notna()]
    addr = comp["addr1"].astype("Int64").astype(str)
    key = comp["card1"].astype(str) + "_" + addr + "_" + comp["P_emaildomain"].astype(str)
    rows = {}
    for c in [f"D{i}" for i in range(1, 16)]:
        sub = pd.DataFrame({"key": key, "day": comp["day"], "raw": comp[c]}).dropna(subset=["raw"])
        sub["start"] = np.floor(sub["day"] - sub["raw"])
        g = sub.groupby("key").agg(
            n=("raw", "size"), days=("day", "nunique"), raw_u=("raw", "nunique"),
            start_u=("start", "nunique"), start_min=("start", "min"), start_max=("start", "max"),
        )
        g = g[(g["n"] >= 2) & (g["days"] >= 2)]
        rows[c] = {
            "groups": len(g),
            "raw_constant": (g["raw_u"] == 1).mean(),
            "day_minus_D_constant": (g["start_u"] == 1).mean(),
            "within_1_day": ((g["start_max"] - g["start_min"]) <= 1).mean(),
        }
    show(rep, pd.DataFrame(rows).T.astype({"groups": int}))

    # ------------------------------------------------------------------------------------------------ 1b
    # Community claim (found on the Kaggle forum, confirmed by Chris Deotte): D9 = hour of the day / 24. Our test:
    # compare floor(D9 x 24) with our own `hour` column (TransactionDT modulo 1 day). Equal, or equal up to a fixed
    # shift (time zone of the hidden reference), would confirm it.
    rep.section("1b. Re-deriving D9: is D9 x 24 the hour of the day? (train)")
    d9 = train0.loc[train0["D9"].notna(), ["D9", "hour"]]
    h9 = np.floor(d9["D9"].astype("float64") * 24 + 1e-6).astype(int)
    shift = (d9["hour"].astype(int) - h9) % 24
    rep.log(f"rows with D9: {len(d9):,} ({pct(len(d9) / len(train0))} of train); D9 range "
            f"[{d9['D9'].min():.4f}, {d9['D9'].max():.4f}]")
    rep.log("most frequent shifts (our hour - floor(D9 x 24)) mod 24, share of rows:")
    for s_val, share in shift.value_counts(normalize=True).head(3).items():
        rep.log(f"  shift {s_val:>2} h: {pct(share)}")

    # ------------------------------------------------------------------------------------------------ 1c
    rep.section("1c. DeviceType missing, with and without an identity row (train)")
    for flag, name in ((1, "identity row present"), (0, "no identity row")):
        part = train0[train0["has_identity"] == flag]
        rep.log(f"{name:<21}: DeviceType missing in {pct(part['DeviceType'].isna().mean())} of {len(part):,} rows")

    # ------------------------------------------------------------------------------------------------ 2
    # Built on the WHOLE table in time order: each row only sees strictly earlier rows of its key (tests check it),
    # so validation and test rows use the real history before them, as production would. No label is used.
    rep.section("2. Behavioural features (past only, no labels)")
    t_feat = time.time()
    feats = build_behaviour_features(df)
    rep.log(f"{feats.shape[1]} features built on {len(df):,} rows in {time.time() - t_feat:.1f} s")
    df = pd.concat([df, feats], axis=1)
    train, valid, _ = (add_model_inputs(part) for part in split.split(df))  # test block not used in this step
    desc = pd.DataFrame(
        {
            "filled": train[feats.columns].notna().mean(),
            "median": train[feats.columns].median(),
            "p90": train[feats.columns].quantile(0.9),
        }
    )
    rep.log("on train: share of rows with a value, median, 90th percentile:")
    show(rep, desc, digits=2)
    y_tr = train[TARGET]
    inf = float("inf")
    rep.log("")
    rep.log("fraud rate by bucket (train):")
    for col, edges, labels in [
        ("uid_n_prev_24h", [0, 1, 2, 5, inf], ["0", "1", "2-4", "5+"]),
        ("uid_hours_since_prev", [0, 1, 24, 720, inf], ["<1h", "1-24h", "1-30d", ">30d"]),
        ("uid_amt_ratio", [0, 0.5, 2, 10, inf], ["<0.5x", "0.5-2x", "2-10x", ">10x"]),
        ("uid_new_email", [0, 0.5, inf], ["seen before", "new"]),
        ("uid_new_device", [0, 0.5, inf], ["seen before", "new"]),
        ("card1_n_prev_24h", [0, 10, 100, 1000, inf], ["0-9", "10-99", "100-999", "1000+"]),
    ]:
        rep.log(f"{col}:")
        show(rep, fraud_by_bucket(train[col], y_tr, edges, labels))

    # ------------------------------------------------------------------------------------------------ 3
    # The step-2 logistic used C = 1.0 and min_frequency = 1000 without tuning. We try a few values and keep the best
    # VALIDATION PR-AUC. One setting at a time (C with min_frequency = 1000, then min_frequency with C = 1.0): a full
    # grid would cost more for little gain. If differences are within noise, the default stays.
    rep.section("3. Logistic settings chosen on validation (step-2 inputs)")
    y_va = valid[TARGET].to_numpy()
    results = {}
    for C, mf in [(0.1, 1000), (1.0, 1000), (10.0, 1000), (1.0, 100), (1.0, 500)]:
        t_fit = time.time()
        pipe = make_logistic(min_frequency=mf, C=C).fit(train, y_tr)
        s = pipe.predict_proba(valid)[:, 1]
        results[(C, mf)] = metrics_table(y_va, {"x": s}).iloc[0]["pr_auc"]
        secs = time.time() - t_fit
        rep.log(f"C = {C:<5} min_frequency = {mf:<5}: valid PR-AUC {results[(C, mf)]:.4f} ({secs:.0f} s)")
    best_C, best_mf = max(results, key=results.get)
    rep.log(f"kept: C = {best_C}, min_frequency = {best_mf}")

    # ------------------------------------------------------------------------------------------------ 4
    # Same pipeline, same settings, plus the behavioural features: counts, amounts, ratios and delays get the
    # counts/deltas treatment (signed log, median + "was missing" indicator, scaling); the 0/1 novelty flags and
    # uid_partial (so the model can trust partial-uid features less) get the plain treatment.
    rep.section("4. Does behaviour help? Logistic with vs without behavioural features (VALIDATION)")
    novelty = ["uid_new_email", "uid_new_device"]
    heavy = [c for c in behaviour_feature_names() if c not in novelty]
    base = make_logistic(min_frequency=best_mf, C=best_C).fit(train, y_tr)
    beh = make_logistic(min_frequency=best_mf, C=best_C, extra_heavy=heavy, extra_plain=novelty + ["uid_partial"])
    beh.fit(train, y_tr)
    scores = {
        "logistic (step 2)": base.predict_proba(valid)[:, 1],
        "logistic + behaviour": beh.predict_proba(valid)[:, 1],
    }
    groups = valid["uid"].to_numpy()
    rep.log(f"validation: {len(valid):,} rows, {valid['uid'].nunique():,} distinct customers (uid), "
            f"base rate {pct(y_va.mean())}")
    show(rep, metrics_table(y_va, scores))
    a, b = scores["logistic (step 2)"], scores["logistic + behaviour"]
    rep.log("")
    rep.log("paired gain (with - without), 95 % interval by customer bootstrap (300 draws):")
    d, lo, hi = difference_interval(y_va, a, b, groups)
    rep.log(f"  PR-AUC:          {d:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
    recall1 = lambda yy, ss: recall_at_alert_rate(yy, ss, 0.01)  # noqa: E731
    d, lo, hi = difference_interval(y_va, a, b, groups, metric=recall1)
    rep.log(f"  recall at 1 %:   {d:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
    for name, s in scores.items():
        lo, hi = metric_interval(y_va, s, groups, metric=recall1)
        rep.log(f"  {name:<21} recall at 1 % interval: [{lo:.3f}, {hi:.3f}]")

    seg = customer_segment(valid, train)
    rep.log("")
    rep.log("by customer segment (segments from train keys and labels only):")
    for name, s in scores.items():
        rep.log(f"{name}:")
        show(rep, metrics_by_segment(y_va, s, seg))
    coefs = logistic_coefficients(beh)
    beh_coefs = coefs[[any(f in c for f in behaviour_feature_names() + ["uid_partial"]) for c in coefs.index]]
    rep.log("")
    rep.log("behavioural inputs, largest coefficients (standardised inputs; read correlated ones together):")
    for col, c in beh_coefs.head(12).items():
        rep.log(f"  {c:+.3f}  {col}")

    # ------------------------------------------------------------------------------------------------ 5
    rep.section("5. Output")
    out = pd.concat([df[[ID_COL]], feats], axis=1)
    out.to_parquet(repo_path(FEATURES_OUT), index=False)
    rep.log(f"written {FEATURES_OUT}: {len(out):,} rows x {out.shape[1]} columns")
    rep.log("test block not used in this step (kept for the final comparison of step 4)")
    rep.log(f"pandas {pd.__version__}; run time {time.time() - t0:.0f} s")
    rep.save()


if __name__ == "__main__":
    main()
