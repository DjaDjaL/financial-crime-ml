"""Project 2A, steps 5-7: calibrate LightGBM A, turn probabilities into decisions by cost, explain with SHAP.

Run from the repository root:
    uv run python scripts/p2a_05_calibration_decision_shap.py
Reads:   data/interim/ieee_clean.parquet (step 1), data/interim/p2a_04_scores.parquet and
         data/interim/lgbm_final.txt (step 4, LightGBM A), configs/split.yaml, configs/costs.yaml
Writes:  reports/p2a_05_calibration_decision_shap.txt
         data/interim/p2a_05_decisions.parquet (validation and test: raw score, calibrated probability, action)

Protocol, fixed BEFORE seeing any result
----------------------------------------
- The model is NOT retrained: LightGBM A as saved by step 4 (trained on train, trees chosen on validation).
- Step 5, calibration: the calibrator (none / Platt / isotonic) is chosen INSIDE validation, by time (fit on days
  124-137, Brier score on days 138-150), then refitted on the whole validation block and applied once to test.
- Step 6, decisions: the policy follows from the cost assumptions (configs/costs.yaml); it has no free parameter to
  tune, so validation is used to compare it with simpler policies and to test the sensitivity to each cost.
  On validation the probabilities are OUT-OF-FOLD (each half calibrated by the other half), so the comparison is
  not flattered by an in-sample calibration. Then one measurement on test, with paired customer-bootstrap intervals.
  Section 6e (added after the first run, which blocked 5 % of payments) adds a business tolerance on good customers
  blocked; its only parameter, a probability floor for blocking, is chosen on validation and applied once to test.
- Step 7, SHAP: on a random sample of 5,000 validation payments (global) and on 3 test payments (local).
Amounts are in US dollars (Official, Vesta: TransactionAmt is the payment amount in USD), so all costs are in USD.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from fincrime.common.config import repo_path
from fincrime.common.metrics import ranking_metrics
from fincrime.common.report import TextReport
from fincrime.common.split import TemporalSplit
from fincrime.common.stats import cluster_bootstrap
from fincrime.fraud.calibration import Calibrator, calibration_metrics, choose_calibrator, reliability_table
from fincrime.fraud.data import AMOUNT_COL, ID_COL, TARGET
from fincrime.fraud.decision import (
    ACTION_NAMES,
    BLOCK,
    REVIEW,
    Costs,
    accept_vs_block_threshold,
    choose_block_floor,
    decide,
    realised_cost,
    summary_table,
    top_share_review,
)
from fincrime.fraud.explain import (
    correlation_groups,
    family_of,
    group_importance,
    local_explanation,
    name_groups,
    shap_values,
)
from fincrime.fraud.models import CATEGORICAL, feature_sets, gain_importance, learn_categories, model_frame

INPUT = "data/interim/ieee_clean.parquet"
SCORES = "data/interim/p2a_04_scores.parquet"
MODEL = "data/interim/lgbm_final.txt"
OUTPUT = "data/interim/p2a_05_decisions.parquet"
FEATURE_SET = "A"  # chosen at step 4
SHAP_SAMPLE = 5_000
CLUSTER_SAMPLE = 20_000
N_BOOT = 300


def show(rep: TextReport, table: pd.DataFrame, digits: int = 3) -> None:
    for line in table.to_string(float_format=lambda v: f"{v:,.{digits}f}").splitlines():
        rep.log("  " + line)


def money_table(table: pd.DataFrame) -> pd.DataFrame:
    """Costs in thousands of USD, counts as integers, shares as percentages: easier to read in the report."""
    out = pd.DataFrame(index=table.index)
    for col in ("total_cost", "fraud_loss", "review_cost", "false_block_cost"):
        out[f"{col}_k$"] = table[col] / 1000
    for col in ("reviews", "blocks", "frauds_stopped", "good_customers_blocked"):
        out[col] = table[col].astype(int)
    out["fraud_$_stopped"] = (100 * table["fraud_amount_stopped_share"]).round(1).astype(str) + " %"
    out["review_hit_rate"] = (100 * table["review_hit_rate"]).round(1).astype(str) + " %"
    return out


def main() -> None:
    rep = TextReport("p2a_05_calibration_decision_shap")
    t0 = time.time()
    import lightgbm as lgb

    df = pd.read_parquet(repo_path(INPUT))
    split = TemporalSplit.from_yaml()
    train, valid, test = split.split(df)
    cols = feature_sets()[FEATURE_SET]
    cat_dtypes = learn_categories(train, CATEGORICAL)  # same categories as step 4 (learned on train)
    x_va, x_te = model_frame(valid, cols, cat_dtypes), model_frame(test, cols, cat_dtypes)
    booster = lgb.Booster(model_file=str(repo_path(MODEL)))

    # ------------------------------------------------------------------------------------------------ 0
    # Sanity check: the reloaded model gives the step-4 scores (same rows, same numbers).
    saved = pd.read_parquet(repo_path(SCORES)).set_index([ID_COL])
    s_va, s_te = booster.predict(x_va), booster.predict(x_te)
    gap = max(np.abs(s_va - saved.loc[valid[ID_COL], "lgbm"].to_numpy()).max(),
              np.abs(s_te - saved.loc[test[ID_COL], "lgbm"].to_numpy()).max())
    y_va, y_te = valid[TARGET].to_numpy(), test[TARGET].to_numpy()
    rep.log(f"LightGBM {FEATURE_SET} reloaded from {MODEL}: {booster.num_trees()} trees, {len(cols)} columns; "
            f"max |score - step-4 score| = {gap:.2e}")
    rep.log(f"valid {len(valid):,} rows (fraud {100 * y_va.mean():.2f} %) | test {len(test):,} rows "
            f"(fraud {100 * y_te.mean():.2f} %); train fraud rate {100 * train[TARGET].mean():.2f} %")

    # ================================================================================================ STEP 5
    rep.section("5a. Calibration of the RAW LightGBM scores")
    rep.log("validation (note: this block chose the number of trees, so it is not perfectly independent):")
    show(rep, pd.DataFrame({"valid raw": calibration_metrics(y_va, s_va)}).T, 4)
    rep.log("reliability, validation, 10 equal-size bins over ALL payments:")
    show(rep, reliability_table(y_va, s_va), 4)
    rep.log("reliability, validation, 10 equal-size bins over the TOP 5 % of scores (where decisions are taken):")
    show(rep, reliability_table(y_va, s_va, top_share=0.05), 3)

    rep.section("5b. Choice of the calibrator inside validation (fit days 124-137, measure days 138-150)")
    chosen, choice_table, p_va_oof = choose_calibrator(s_va, y_va, valid["day"].to_numpy())
    show(rep, choice_table, 5)
    rep.log(f"chosen (lowest Brier on the second half): {chosen}")
    calibrator = Calibrator(chosen).fit(s_va, y_va)  # refitted on the whole validation block
    p_te = calibrator.transform(s_te)

    rep.section("5c. FINAL TEST, measured once: raw vs calibrated")
    show(rep, pd.DataFrame({"test raw": calibration_metrics(y_te, s_te),
                            f"test {chosen}": calibration_metrics(y_te, p_te)}).T, 4)
    rep.log("reliability on test, top 5 % of scores, raw then calibrated:")
    show(rep, reliability_table(y_te, s_te, top_share=0.05), 3)
    show(rep, reliability_table(y_te, p_te, top_share=0.05), 3)
    rep.log("ranking is (almost) unchanged by a monotone calibration:")
    show(rep, pd.DataFrame({"raw": ranking_metrics(y_te, s_te), chosen: ranking_metrics(y_te, p_te)}).T)

    # ================================================================================================ STEP 6
    costs = Costs.from_yaml()
    rep.section("6a. Cost assumptions (configs/costs.yaml) and what they imply")
    rep.log(f"missed fraud = amount; review = {costs.review:.0f} $; legitimate payment blocked = "
            f"{costs.false_block_fixed:.0f} $ + {100 * costs.false_block_share_of_amount:.0f} % of amount; "
            f"review capacity = {100 * costs.daily_review_capacity_share:.1f} % of each day's payments")
    rep.log("block instead of accept when p > c_block / (amount + c_block); review worth its cost when "
            "min(p x amount, (1-p) x c_block) > c_review:")
    for m in (20, 100, 500, 2000):
        c_block = costs.false_block_fixed + costs.false_block_share_of_amount * m
        p_review = costs.review / m
        rep.log(f"  amount {m:>5} $: block above p = {accept_vs_block_threshold(m, c_block):.3f}; "
                f"review worth it from p = {p_review:.3f} (if capacity allows)")
    amt_va, amt_te = valid[AMOUNT_COL].to_numpy(), test[AMOUNT_COL].to_numpy()
    day_va, day_te = valid["day"].to_numpy(), test["day"].to_numpy()

    def policies(p_cal, raw, amount, day, c: Costs) -> dict[str, np.ndarray]:
        return {
            "accept all": np.zeros(len(raw), dtype=int),
            "top 1 % review (steps 2-4)": top_share_review(raw, day, c.daily_review_capacity_share),
            "cost, raw scores": decide(raw, amount, day, c),
            "cost, review only": decide(p_cal, amount, day, c, allow_block=False),
            "cost, calibrated": decide(p_cal, amount, day, c),
        }

    rep.section("6b. Policies on validation (out-of-fold calibrated probabilities)")
    pol_va = policies(p_va_oof, s_va, amt_va, day_va, costs)
    show(rep, money_table(summary_table(y_va, amt_va, pol_va, costs)), 1)
    rep.log(f"(fraud amount in the block: {y_va @ amt_va / 1000:,.1f} k$; payments: {len(y_va):,})")

    rep.section("6c. Sensitivity on validation: each cost halved / doubled, capacity halved / doubled")
    rows = {}
    scenarios = [("base", {})] + [(f"{k} x{f}", {k: f}) for k in ("review", "false_block_fixed",
                                                                  "daily_review_capacity_share") for f in (0.5, 2.0)]
    for name, factors in scenarios:
        c = costs.scaled(**factors)
        a_cost = decide(p_va_oof, amt_va, day_va, c)
        a_top = top_share_review(s_va, day_va, c.daily_review_capacity_share)
        cost_pol = realised_cost(y_va, amt_va, a_cost, c).sum()
        cost_top = realised_cost(y_va, amt_va, a_top, c).sum()
        rows[name] = {"cost_policy_k$": cost_pol / 1000, "top_share_k$": cost_top / 1000,
                      "saving_k$": (cost_top - cost_pol) / 1000, "reviews": int((a_cost == REVIEW).sum()),
                      "blocks": int((a_cost == BLOCK).sum()),
                      "good_blocked": int(((a_cost == BLOCK) & (y_va == 0)).sum())}
    show(rep, pd.DataFrame(rows).T, 1)

    rep.section("6d. FINAL TEST, measured once")
    pol_te = policies(p_te, s_te, amt_te, day_te, costs)
    show(rep, money_table(summary_table(y_te, amt_te, pol_te, costs)), 1)
    rep.log(f"(fraud amount in the block: {y_te @ amt_te / 1000:,.1f} k$; payments: {len(y_te):,})")
    groups = test["uid"].to_numpy()
    rep.log("")
    rep.log(f"paired cost differences on test, 95 % interval ({N_BOOT} customer-bootstrap draws), in k$:")
    base = realised_cost(y_te, amt_te, pol_te["top 1 % review (steps 2-4)"], costs)
    for name in ("cost, raw scores", "cost, review only", "cost, calibrated"):
        diff = realised_cost(y_te, amt_te, pol_te[name], costs) - base
        boot = cluster_bootstrap(groups, lambda idx, d=diff: float(d[idx].sum()), n_boot=N_BOOT)
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        rep.log(f"  {name:<18} - top 1 % review: {diff.sum() / 1000:+,.1f} [{lo / 1000:+,.1f}, {hi / 1000:+,.1f}]")

    rep.section("6e. Limit on good customers blocked: block only when p >= floor (chosen on validation)")
    rep.log(f"tolerance (configs/costs.yaml): at most {100 * costs.max_good_block_share:.2f} % of legitimate "
            "payments blocked; lowest floor that respects it is chosen")
    floor, floor_table = choose_block_floor(p_va_oof, y_va, amt_va, day_va, costs)
    shown = floor_table.copy()
    shown["total_cost"] = shown["total_cost"] / 1000
    shown["good_block_share"] = (100 * shown["good_block_share"]).round(3).astype(str) + " %"
    show(rep, shown.rename(columns={"total_cost": "total_cost_k$"}), 1)
    rep.log(f"chosen floor: {floor}")
    a_floor_te = decide(p_te, amt_te, day_te, costs, block_floor=floor)
    pol_floor = {"top 1 % review (steps 2-4)": pol_te["top 1 % review (steps 2-4)"],
                 "cost, calibrated (no floor)": pol_te["cost, calibrated"],
                 f"cost, calibrated, floor {floor}": a_floor_te}
    rep.log("FINAL TEST, measured once:")
    show(rep, money_table(summary_table(y_te, amt_te, pol_floor, costs)), 1)
    n_good = int((y_te == 0).sum())
    rep.log(f"legitimate payments blocked on test: {int(((a_floor_te == BLOCK) & (y_te == 0)).sum()):,} of "
            f"{n_good:,} ({100 * ((a_floor_te == BLOCK) & (y_te == 0)).sum() / n_good:.3f} %)")
    diff = realised_cost(y_te, amt_te, a_floor_te, costs) - base
    boot = cluster_bootstrap(groups, lambda idx, d=diff: float(d[idx].sum()), n_boot=N_BOOT)
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    rep.log(f"paired cost difference vs top 1 % review, in k$: {diff.sum() / 1000:+,.1f} [{lo / 1000:+,.1f}, "
            f"{hi / 1000:+,.1f}]")
    actions_te = a_floor_te  # the policy kept for the local explanations and the output file

    # ================================================================================================ STEP 7
    rep.section("7a. SHAP: check and global importance by column (5,000 validation payments)")
    sample = valid.sample(n=min(SHAP_SAMPLE, len(valid)), random_state=0).index
    x_s = x_va.loc[sample]
    t_shap = time.time()
    shap, base_value = shap_values(booster, x_s)
    raw = booster.predict(x_s, raw_score=True)
    rep.log(f"TreeSHAP in {time.time() - t_shap:.0f} s; base value (log-odds) {base_value[0]:.3f} "
            f"= probability {1 / (1 + np.exp(-base_value[0])):.3f}")
    additivity_gap = np.abs(base_value + shap.sum(axis=1) - raw).max()
    rep.log(f"additivity: max |base + sum of SHAP - raw score| = {additivity_gap:.2e}")
    mean_abs = shap.abs().mean().sort_values(ascending=False)
    gain = gain_importance(booster).reindex(mean_abs.index)
    rho = spearmanr(mean_abs.to_numpy(), gain.to_numpy()).statistic
    rep.log(f"rank agreement with step-4 gain importance (Spearman over {len(cols)} columns): {rho:.2f}")
    direction = {c: spearmanr(pd.to_numeric(x_s[c], errors="coerce"), shap[c], nan_policy="omit").statistic
                 if c not in CATEGORICAL else np.nan for c in mean_abs.index[:20]}
    top_cols = pd.DataFrame({"mean_abs_shap": mean_abs.head(20), "share": (mean_abs / mean_abs.sum()).head(20),
                             "gain_rank": gain.rank(ascending=False).head(20).astype(int),
                             "value_vs_shap_rho": pd.Series(direction)})
    rep.log("top 20 columns (value_vs_shap_rho > 0: higher value -> pushes towards fraud; categorical: blank):")
    show(rep, top_cols, 3)

    rep.section("7b. SHAP by family of columns")
    families = pd.Series({c: family_of(c) for c in cols})
    fam = group_importance(shap, families)
    fam["n_columns"] = fam["n_columns"].astype(int)
    show(rep, fam[["mean_abs_shap", "share", "n_columns"]], 3)
    naive = mean_abs.groupby(families).sum() / mean_abs.sum()
    rep.log("for comparison, share if members' mean |SHAP| were simply added (double counts opposite pushes): "
            + ", ".join(f"{k} {100 * v:.0f} %" for k, v in naive.sort_values(ascending=False).head(4).items()))

    rep.section(f"7c. SHAP by correlation cluster (|rank r| >= 0.9, {CLUSTER_SAMPLE:,} training rows)")
    numeric = [c for c in cols if c not in CATEGORICAL]
    x_clu = model_frame(train.sample(n=min(CLUSTER_SAMPLE, len(train)), random_state=0), numeric, {})
    clusters = correlation_groups(x_clu)
    groups_all = pd.concat([name_groups(clusters, mean_abs), pd.Series({c: c for c in CATEGORICAL})])
    clu = group_importance(shap, groups_all)
    sizes = clusters.value_counts()
    rep.log(f"{len(numeric)} numeric columns -> {clusters.nunique()} clusters ({(sizes > 1).sum()} with 2+ columns, "
            f"largest {sizes.max()} columns); categorical columns kept alone")
    rep.log("top 15 groups:")
    for name, r in clu.head(15).iterrows():
        rep.log(f"  {100 * r['share']:5.1f} %  {name:<22} {int(r['n_columns']):>3} col.  "
                + ", ".join(r["members"][:8]) + (" ..." if r["n_columns"] > 8 else ""))

    rep.section("7d. Local explanations: 3 test payments")
    k = int(np.floor(0.01 * len(test)))
    top = np.argsort(-s_te, kind="stable")[:k]
    in_top = np.zeros(len(test), dtype=bool)
    in_top[top] = True
    cases = {
        "highest-scored fraud (alert, correct)": top[y_te[top] == 1][0],
        "highest-scored legitimate payment (false alarm)": top[y_te[top] == 0][0],
        "largest missed fraud (not in the top 1 %)": np.flatnonzero(~in_top & (y_te == 1))[
            np.argmax(amt_te[~in_top & (y_te == 1)])],
    }
    for label, i in cases.items():
        row = x_te.iloc[[i]]
        sv, bv = shap_values(booster, row)
        rep.log(f"{label}: TransactionID {test[ID_COL].iloc[i]}, amount {amt_te[i]:,.2f} $, ProductCD "
                f"{test['ProductCD'].iloc[i]}, raw score {s_te[i]:.3f}, calibrated {p_te[i]:.3f}, "
                f"decision {ACTION_NAMES[int(actions_te[i])]}, label {int(y_te[i])}")
        rep.log(f"  base {bv[0]:+.2f} + contributions {sv.iloc[0].sum():+.2f} = log-odds "
                f"{bv[0] + sv.iloc[0].sum():+.2f}; the 8 largest contributions:")
        show(rep, local_explanation(sv.iloc[0], row.iloc[0]), 3)

    # ------------------------------------------------------------------------------------------------ output
    rep.section("8. Output")
    out = pd.concat([
        pd.DataFrame({ID_COL: valid[ID_COL].to_numpy(), "block": "valid", "score": s_va, "p_calibrated": p_va_oof,
                      "action": pd.Series(decide(p_va_oof, amt_va, day_va, costs, block_floor=floor))
                      .map(ACTION_NAMES).to_numpy()}),
        pd.DataFrame({ID_COL: test[ID_COL].to_numpy(), "block": "test", "score": s_te, "p_calibrated": p_te,
                      "action": pd.Series(actions_te).map(ACTION_NAMES).to_numpy()}),
    ])
    out.to_parquet(repo_path(OUTPUT), index=False)
    rep.log(f"written {OUTPUT} ({len(out):,} rows; validation probabilities are out-of-fold)")
    rep.log(f"lightgbm {lgb.__version__}; run time {(time.time() - t0) / 60:.1f} min")
    rep.save()


if __name__ == "__main__":
    main()
