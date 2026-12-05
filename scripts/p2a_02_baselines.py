"""Project 2A, step 2: four data checks left open by step 1, then the three reference models.

Run from the repository root:
    uv run python scripts/p2a_02_baselines.py
Reads:   data/interim/ieee_clean.parquet (step 1), configs/split.yaml
Writes:  reports/p2a_02_baselines.txt
         data/interim/p2a_02_scores.parquet   (validation and test scores of each baseline, for later comparison)

Sections
--------
1. Data checks (decided after step 1, document "E. Modifications"):
   1a. ProductCD x identity: why do 75 % of payments have no identity row?
   1b. Text columns: stray spaces or case variants that would split a category?
   1c. Contamination delay: how long after a customer's first fraud do the next frauds come? (justifies the buffer)
   1d. The prototype's 43 % "known customers": rebuild its uid exactly and confirm (or not) the suspected bug.
   All checks use the TRAINING block, except 1d which reproduces the prototype's test-block figure.
2. Baseline 1, random score.   3. Baseline 2, rules.   4. Baseline 3, logistic regression.
5. Comparison on validation and test, test by customer segment, bootstrap intervals.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from fincrime.common.config import repo_path
from fincrime.common.report import TextReport
from fincrime.common.split import TemporalSplit
from fincrime.fraud.baselines import RuleScorer, add_model_inputs, logistic_coefficients, make_logistic
from fincrime.fraud.data import AMOUNT_COL, ID_COL, TARGET, TIME_COL, text_anomalies
from fincrime.fraud.evaluation import SEGMENTS, customer_segment, metrics_by_segment, metrics_table, pr_auc_interval

INPUT = "data/interim/ieee_clean.parquet"
SCORES_OUT = "data/interim/p2a_02_scores.parquet"
SECONDS_PER_DAY = 86_400


def pct(x: float) -> str:
    return f"{100 * x:.2f} %"


def show(rep: TextReport, table: pd.DataFrame, digits: int = 3) -> None:
    """Log a table line by line (floats rounded), so it lands in the text report too."""
    for line in table.to_string(float_format=lambda v: f"{v:.{digits}f}").splitlines():
        rep.log("  " + line)


def main() -> None:
    rep = TextReport("p2a_02_baselines")
    t0 = time.time()

    # ------------------------------------------------------------------------------------------------ 0. load
    # The clean table of step 1 is read as is; the split is recomputed from configs/split.yaml (single source of
    # truth). add_model_inputs() only adds row-wise columns (log amount, hour on a circle), so it is safe on all rows.
    df = pd.read_parquet(repo_path(INPUT))
    split = TemporalSplit.from_yaml()
    train, valid, test = (add_model_inputs(part) for part in split.split(df))
    rep.log(f"loaded {INPUT}: {len(df):,} rows x {df.shape[1]} columns")
    for name, part in (("train", train), ("valid", valid), ("test", test)):
        rep.log(f"{name:<5}: {len(part):>8,} rows, fraud {pct(part[TARGET].mean())}")

    # ------------------------------------------------------------------------------------------------ 1a
    # Hypothesis (ours, step 1): identity data come from a device-fingerprint tool that is not used for every
    # product or merchant. If so, the share of payments with identity should differ strongly by ProductCD.
    rep.section("1a. ProductCD x identity (train)")
    by_product = train.groupby("ProductCD", observed=True).agg(
        rows=(TARGET, "size"), identity_share=("has_identity", "mean"), fraud_rate=(TARGET, "mean")
    )
    by_product["share_of_rows"] = by_product["rows"] / len(train)
    show(rep, by_product.sort_values("rows", ascending=False))

    # ------------------------------------------------------------------------------------------------ 1b
    rep.section("1b. Text columns: stray spaces and case variants (train)")
    text_cols = [c for c in train.select_dtypes(include=["object", "string"]).columns if c not in ("uid",)]
    anomalies = text_anomalies(train, text_cols)
    flagged = anomalies[(anomalies["with_spaces"] > 0) | (anomalies["case_or_space_collisions"] > 0)]
    rep.log(f"{len(text_cols)} text columns checked; {len(flagged)} with a potential problem")
    if len(flagged):
        show(rep, flagged.set_index("column"))

    # ------------------------------------------------------------------------------------------------ 1c
    # Contamination delay. For every customer (uid) with at least one fraud in train, the first fraud is the
    # "chargeback" event; every LATER fraud of the same uid is measured in days after it. If most later frauds come
    # within a few days, a short buffer removes much of the contamination; if they spread over weeks, it does not,
    # and the known/new segmentation is essential. Complete uids only (a partial uid like card1_NA_D1n can merge
    # several customers, which would invent "later frauds" of a different person).
    rep.section("1c. Contamination delay: days between a customer's first fraud and its later frauds (train)")
    frauds = train.loc[(train[TARGET] == 1) & (train["uid_partial"] == 0), ["uid", TIME_COL]]
    first = frauds.groupby("uid")[TIME_COL].transform("min")
    delay = ((frauds[TIME_COL] - first) / SECONDS_PER_DAY)[frauds[TIME_COL] > first]
    rep.log(f"complete-uid frauds: {len(frauds):,}; of which later frauds (after the uid's first one): {len(delay):,}")
    if delay.empty:
        rep.log("no customer with more than one fraud: nothing to measure")
    else:
        q = delay.quantile([0.25, 0.5, 0.75, 0.9])
        rep.log("delay in days: 25th pct {:.1f}, median {:.1f}, 75th pct {:.1f}, 90th pct {:.1f}".format(*q))
        for d in (1, 3, 7, 14, 30, 60):
            rep.log(f"  later frauds within {d:>2} days of the first one: {pct((delay <= d).mean())}")
    span = frauds.groupby("uid")[TIME_COL].agg(lambda s: (s.max() - s.min()) / SECONDS_PER_DAY)
    span = span[span > 0]
    rep.log(f"uids with frauds on more than one moment: {len(span):,}; span first->last fraud: "
            f"median {span.median():.1f} days, 90th pct {span.quantile(0.9):.1f} days")

    # ------------------------------------------------------------------------------------------------ 1d
    # The prototype built: uid = card1.astype(str) + "_" + addr1.astype(str) + "_" + D1n.astype(str), with
    # D1n = day - D1. Under pandas 3, astype(str) keeps missing values missing, text + missing = missing, so every
    # uid with a missing part became missing; and isin() treats missing as equal to missing. Expected: the prototype's
    # known share (~43 %) is reproduced with its formula and drops to ~33 % once missing uids are excluded.
    rep.section("1d. Prototype uid check (test block, prototype formula)")

    def prototype_uid(part: pd.DataFrame) -> pd.Series:
        d1n = part["day"] - part["D1"]
        return part["card1"].astype(str) + "_" + part["addr1"].astype(str) + "_" + d1n.astype(str)

    proto_train, proto_test = prototype_uid(train), prototype_uid(test)
    proto_known = proto_test.isin(set(proto_train))
    rep.log(f"pandas {pd.__version__}: prototype uids missing in test: {pct(proto_test.isna().mean())}")
    rep.log(f"prototype formula, known share in test:            {pct(proto_known.mean())}")
    rep.log(f"same, counting missing uids as NOT known:          {pct((proto_known & proto_test.notna()).mean())}")
    rep.log(f"step-1 uid (NA written explicitly), known share:  {pct(test['uid'].isin(set(train['uid'])).mean())}")

    # ------------------------------------------------------------------------------------------------ 2
    # Random score: its expected PR-AUC is the fraud rate of the block. Computed once with a fixed seed for the record.
    rep.section("2. Baseline 1: random score")
    rep.log("a random score ranks frauds no better than chance: its PR-AUC is the block's fraud rate (see section 5)")
    rng = np.random.default_rng(0)
    scores: dict[str, dict[str, np.ndarray]] = {"valid": {}, "test": {}}
    for name, part in (("valid", valid), ("test", test)):
        scores[name]["random"] = rng.random(len(part))

    # ------------------------------------------------------------------------------------------------ 3
    rep.section("3. Baseline 2: rules (thresholds learned on train)")
    rules = RuleScorer().fit(train)
    rep.log(f"high_amount threshold (95th pct of train amounts): {rules.amount_threshold_:.2f} USD")
    rep.log(f"risky e-mail providers (train fraud rate >= 2x base, >= 1000 rows): {rules.risky_providers_}")
    flags = rules.flags(train)
    base = train[TARGET].mean()
    per_flag = pd.DataFrame(
        {
            "share_flagged": flags.mean(),
            "fraud_rate_if_flagged": [train.loc[flags[c] == 1, TARGET].mean() for c in flags.columns],
        },
        index=flags.columns,
    )
    per_flag["lift"] = per_flag["fraud_rate_if_flagged"] / base
    rep.log(f"each flag on train (lift = fraud rate if flagged / base rate {pct(base)}):")
    show(rep, per_flag)
    n_flags = flags.sum(axis=1)
    by_count = train.groupby(n_flags)[TARGET].agg(["size", "mean"])
    by_count.columns = ["rows", "fraud_rate"]
    rep.log("train rows and fraud rate by number of flags raised:")
    show(rep, by_count)
    for name, part in (("valid", valid), ("test", test)):
        scores[name]["rules"] = rules.score(part)

    # ------------------------------------------------------------------------------------------------ 4
    rep.section("4. Baseline 3: logistic regression (fitted on train)")
    logit = make_logistic()
    t_fit = time.time()
    logit.fit(train, train[TARGET])
    n_inputs = len(logit.named_steps["prep"].get_feature_names_out())
    rep.log(f"fitted in {time.time() - t_fit:.0f} s on {len(train):,} rows; {n_inputs} model inputs after encoding; "
            f"iterations: {int(logit.named_steps['model'].n_iter_[0])}")
    rep.log("largest coefficients (inputs standardised; + raises the odds of fraud, - lowers them).")
    rep.log("Note: the 'missing' levels of DeviceType, os_family and browser_family are almost the same column as")
    rep.log("has_identity = 0 (no identity row -> all three missing); the L2 penalty splits the effect between them,")
    rep.log("so read them together, not one by one.")
    for col, c in logistic_coefficients(logit).head(15).items():
        rep.log(f"  {c:+.3f}  {col}")
    for name, part in (("valid", valid), ("test", test)):
        scores[name]["logistic"] = logit.predict_proba(part)[:, 1]

    # ------------------------------------------------------------------------------------------------ 5
    rep.section("5. Comparison")
    for name, part in (("valid", valid), ("test", test)):
        rep.log(f"{name} block (base rate {pct(part[TARGET].mean())}):")
        show(rep, metrics_table(part[TARGET].to_numpy(), scores[name]))
    rep.log("prototype, test block, for reference: rules PR-AUC 0.085, logistic 0.20, LightGBM 0.53")

    seg = customer_segment(test, train)
    rep.log("")
    rep.log("test block by customer segment (from train keys and labels only):")
    sizes = seg.value_counts().reindex(SEGMENTS)
    for s_name in SEGMENTS:
        m = seg == s_name
        rep.log(f"  {s_name:<17}: {sizes[s_name]:>6,} rows ({pct(sizes[s_name] / len(test))}), "
                f"fraud {pct(test.loc[m, TARGET].mean())}, partial uids {pct(test.loc[m, 'uid_partial'].mean())}")
    y_test = test[TARGET].to_numpy()
    for model in ("rules", "logistic"):
        rep.log(f"{model} on test, by segment (compare each PR-AUC with that segment's base_rate):")
        show(rep, metrics_by_segment(y_test, scores["test"][model], seg))

    rep.log("")
    rep.log("95 % interval of test PR-AUC, bootstrap by customer (300 resamples of whole uids):")
    groups = test["uid"].to_numpy()
    for model in ("rules", "logistic"):
        lo, hi = pr_auc_interval(y_test, scores["test"][model], groups)
        rep.log(f"  {model:<9}: [{lo:.3f}, {hi:.3f}]")

    # ------------------------------------------------------------------------------------------------ 6. save
    out = pd.concat(
        [
            pd.DataFrame({ID_COL: part[ID_COL].to_numpy(), "block": name, **scores[name]})
            for name, part in (("valid", valid), ("test", test))
        ]
    )
    out.to_parquet(repo_path(SCORES_OUT), index=False)
    rep.section("6. Output")
    rep.log(f"written {SCORES_OUT}: {len(out):,} rows (scores of each baseline on valid and test)")
    rep.log(f"pandas {pd.__version__}; run time {time.time() - t0:.0f} s; amount column used: {AMOUNT_COL}")
    rep.save()


if __name__ == "__main__":
    main()
