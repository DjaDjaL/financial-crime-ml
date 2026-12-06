"""Project 2B, step 2: amounts in USD, the frozen temporal split, and typology rules as the first reference model.

Run from the repository root:
    uv run python scripts/p2b_02_split_and_rules.py
Reads:   data/interim/aml_clean.parquet (step 1), configs/split_aml.yaml, configs/rules.yaml
Writes:  data/interim/aml_step2.parquet     step-1 table + amount_usd + block + rule features, flags and score
         reports/p2b_02_split_and_rules.txt everything printed below
         reports/figures/p2b_02_*.png       two figures (not versioned)

Sections (each answers a question left open by step 1, see the step-1 document, part G):
 1. Exchange rates -> amount_usd (step 1 showed fixed rates: amounts can now be compared across currencies).
 2. The atypical days (1, 2 and 9 September) and the entity with 7,820 accounts.
 3. Split: three candidates compared on the same measures, then the frozen split of configs/split_aml.yaml.
 4. Rule features (past only) and thresholds learned on train (no label).
 5. What each rule catches, on TRAIN only (diagnostics; validation and test are not looked at rule by rule).
 6. The rule score evaluated on validation and test (ranking metrics, F1 for IBM comparability, bootstrap).
 7. Recall by laundering pattern on test.
 8. Output.

Expected run time on a laptop: about 2 to 4 minutes.
"""

from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from fincrime.aml.data import TARGET, add_amount_usd, usd_rates  # noqa: E402
from fincrime.aml.rules import RULES, RuleConfig, learn_thresholds, rule_features, rule_flags, rule_score  # noqa: E402
from fincrime.common.config import load_yaml, repo_path  # noqa: E402
from fincrime.common.metrics import best_rate_by_f1, f1_at_alert_rate, ranking_metrics  # noqa: E402
from fincrime.common.report import TextReport  # noqa: E402
from fincrime.common.split import TemporalSplit  # noqa: E402
from fincrime.common.stats import cluster_bootstrap  # noqa: E402

IN_TABLE = "data/interim/aml_clean.parquet"
OUT_TABLE = "data/interim/aml_step2.parquet"
FIG_DIR = "reports/figures"
ALERT_RATES = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02)  # shares of transactions flagged, for the F1 choice
N_BOOT = 200


def pct(x: float) -> str:
    return f"{100 * x:.3f} %"


def fmt(t: pd.DataFrame) -> str:
    return t.to_string(float_format=lambda v: f"{v:,.4f}")


def block_summary(df: pd.DataFrame, block: pd.Series, attempt_start: pd.Series) -> pd.DataFrame:
    """Rows, laundering, rate per block, and the share of the block's laundering that belongs to an attempt which
    STARTED BEFORE the block began ("spill-over": the model may have seen the beginning of that attempt in training).
    """
    rows = []
    for name in ("train", "valid", "test", "unused"):
        m = (block == name).to_numpy()
        if not m.any():
            continue
        sub = df.loc[m]
        start = sub["timestamp"].min()
        laund = sub[TARGET] == 1
        in_att = laund & (sub["attempt_id"] >= 0)
        started_before = in_att & (sub["attempt_id"].map(attempt_start) < start)
        rows.append({
            "block": name, "first": str(start), "last": str(sub["timestamp"].max()), "rows": int(m.sum()),
            "share_rows_%": 100 * m.mean(), "laundering": int(laund.sum()), "rate_%": 100 * laund.mean(),
            "in_documented_attempt": int(in_att.sum()),
            "attempt_started_before_block_%": 100 * started_before.sum() / max(1, in_att.sum()),
        })
    return pd.DataFrame(rows).set_index("block")


def main() -> None:
    rep = TextReport("p2b_02_split_and_rules")
    t0 = time.time()
    repo_path(FIG_DIR).mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(repo_path(IN_TABLE))
    rep.log(f"loaded {IN_TABLE}: {len(df):,} rows x {df.shape[1]} columns")

    # -------------------------------------------------------------------------------------------- 1. USD
    # Step 1: within each currency pair the rate is (almost) constant. One value per currency, then amount_usd.
    rep.section("1. Exchange rates and amounts in USD")
    rates = usd_rates(df)
    rep.log(fmt(rates))
    df = add_amount_usd(df, rates)
    cross = df["cross_currency"] == 1
    rec_usd = df.loc[cross, "amount_received"] * df.loc[cross, "receiving_currency"].astype("string").map(
        rates["usd_per_unit"]).astype("float64")
    gap = (rec_usd / df.loc[cross, "amount_usd"] - 1).abs()
    rep.log(f"check on {int(cross.sum()):,} cross-currency rows: |received in USD / paid in USD - 1| "
            f"median {gap.median():.2e}, p99 {gap.quantile(0.99):.2e}, max {gap.max():.2e}")
    rep.log("amount_usd quantiles [1, 25, 50, 75, 99 %]:")
    q = [0.01, 0.25, 0.5, 0.75, 0.99]
    for lab, m in (("legitimate", df[TARGET] == 0), ("laundering", df[TARGET] == 1)):
        rep.log(f"  {lab:>10}: {np.round(df.loc[m, 'amount_usd'].quantile(q).to_numpy(), 2)}")

    # -------------------------------------------------------------------------------------------- 2. odd days
    rep.section("2. Atypical days and the largest entity")
    share = pd.crosstab(df["day"], df["payment_format"], normalize="index") * 100
    typical = share.loc[[4, 5, 6, 7]].mean().rename("days 4-7 (mean)")
    rep.log("payment format mix (% of the day's transactions):")
    rep.log(fmt(pd.concat([share.loc[[0, 1, 8]], typical.to_frame().T])))
    rep.log("transactions per day by sender entity type (thousands):")
    rep.log(fmt(pd.crosstab(df["day"], df["from_entity_type"]).loc[[0, 1, 4, 8]] / 1e3))
    cols = ["key", "entity", "type"]
    senders = df[["from_key", "from_entity_id", "from_entity_type"]].set_axis(cols, axis=1)
    receivers = df[["to_key", "to_entity_id", "to_entity_type"]].set_axis(cols, axis=1)
    acc_per_entity = pd.concat([senders, receivers]).drop_duplicates("key")
    sizes = acc_per_entity.groupby(["entity", "type"]).size().sort_values(ascending=False)
    rep.log(f"largest entities by accounts used in transactions: {sizes.head(5).to_dict()}")
    big = sizes.index[0][0]
    m_big = (df["from_entity_id"] == big) | (df["to_entity_id"] == big)
    rep.log(f"largest entity {big}: {int(m_big.sum()):,} transactions ({pct(m_big.mean())}), "
            f"laundering rate {pct(df.loc[m_big, TARGET].mean())}, formats "
            f"{df.loc[m_big, 'payment_format'].value_counts().head(3).to_dict()}")
    by_type = acc_per_entity.groupby("type").agg(entities=("entity", "nunique"), accounts=("key", "size"))
    by_type["accounts_per_entity"] = by_type["accounts"] / by_type["entities"]
    rep.log(fmt(by_type))

    # -------------------------------------------------------------------------------------------- 3. split
    # Three candidates measured the same way. The frozen one (C) was written in configs/split_aml.yaml before any
    # model; the comparison shows what the alternatives would have implied.
    rep.section("3. Temporal split: candidates and the frozen split")
    attempt_start = df.loc[df["attempt_id"] >= 0].groupby("attempt_id")["timestamp"].min()
    order = df["timestamp"].sort_values(kind="stable")

    def by_count(mask: pd.Series) -> pd.Series:
        ts = order[mask.loc[order.index]]
        c1, c2 = ts.iloc[int(0.6 * len(ts)) - 1], ts.iloc[int(0.8 * len(ts)) - 1]
        out = pd.Series("unused", index=df.index)
        out[mask & (df["timestamp"] <= c1)] = "train"
        out[mask & (df["timestamp"] > c1) & (df["timestamp"] <= c2)] = "valid"
        out[mask & (df["timestamp"] > c2)] = "test"
        return out

    split = TemporalSplit.from_yaml("configs/split_aml.yaml")
    candidates = {
        "A. IBM-like 60/20/20 by transactions, all 18 days": by_count(pd.Series(True, index=df.index)),
        "B. 60/20/20 by transactions, main period (days 0-9)": by_count(df["day"] <= 9),
        "C. FROZEN: days 0-5 / 6-7 / 8-9, tail unused": split.assign(df["day"]),
    }
    for name, block in candidates.items():
        rep.log(f"--- {name}")
        rep.log(fmt(block_summary(df, block, attempt_start)))
    df["block"] = candidates["C. FROZEN: days 0-5 / 6-7 / 8-9, tail unused"].astype("category")

    # -------------------------------------------------------------------------------------------- 4. rule features
    rep.section("4. Rule features (past only) and thresholds learned on train")
    cfg = RuleConfig.from_dict(load_yaml("configs/rules.yaml"))
    t1 = time.time()
    feats = rule_features(df, cfg)
    rep.log(f"features computed on all {len(df):,} rows in {time.time() - t1:,.0f} s (history crosses blocks)")
    train = (df["block"] == "train").to_numpy()
    thresholds = learn_thresholds(feats.loc[train], cfg)
    rep.log(f"thresholds (train quantile {cfg.quantile}, floors {cfg.fan_out_min}/{cfg.fan_in_min}): {thresholds}")
    rep.log("feature quantiles on train [50, 90, 99, 99.9 %]:")
    for c in ("out_new_receivers", "in_new_senders", "received_usd", "struct_count", "reciprocal_count"):
        rep.log(f"  {c:>18}: {np.round(feats.loc[train, c].quantile([0.5, 0.9, 0.99, 0.999]).to_numpy(), 1)}")
    flags = rule_flags(feats, thresholds, cfg)
    df["rule_score"] = rule_score(flags, df["amount_usd"])

    # -------------------------------------------------------------------------------------------- 5. per rule, train
    rep.section("5. What each rule catches (TRAIN only)")
    ytr = df.loc[train, TARGET].to_numpy()
    base = ytr.mean()
    rows = []
    for r in RULES:
        f = flags.loc[train, r].to_numpy() == 1
        rate_fired = ytr[f].mean() if f.any() else np.nan
        rows.append({"rule": r, "fires_%": 100 * f.mean(), "laundering_rate_when_fired_%": 100 * rate_fired,
                     "lift": rate_fired / base, "recall_%": 100 * ytr[f].sum() / ytr.sum()})
    n_fired = flags.loc[train, list(RULES)].sum(axis=1).to_numpy()
    rows.append({"rule": "any rule", "fires_%": 100 * (n_fired > 0).mean(),
                 "laundering_rate_when_fired_%": 100 * ytr[n_fired > 0].mean(), "lift": ytr[n_fired > 0].mean() / base,
                 "recall_%": 100 * ytr[n_fired > 0].sum() / ytr.sum()})
    rep.log(fmt(pd.DataFrame(rows).set_index("rule")))
    rep.log(f"train base rate: {pct(base)}")
    rep.log("laundering rate by number of rules fired (train):")
    by_n = pd.DataFrame({"n": n_fired, "y": ytr}).groupby("n")["y"].agg(["size", "mean"])
    by_n["mean"] *= 100
    rep.log(fmt(by_n.rename(columns={"size": "rows", "mean": "rate_%"})))

    # -------------------------------------------------------------------------------------------- 6. evaluation
    # The alert rate used for F1 is chosen on validation, then applied once to test (as a threshold would be).
    rep.section("6. Rule score on validation and test")
    results = {}
    for blk in ("valid", "test"):
        m = (df["block"] == blk).to_numpy()
        y, s = df.loc[m, TARGET].to_numpy(), df.loc[m, "rule_score"].to_numpy()
        res = ranking_metrics(y, s, rate=0.01)
        for r in (0.001, 0.005):
            k = max(1, int(np.floor(r * len(y))))
            top = np.argsort(-s, kind="stable")[:k]
            res[f"recall@{r:.1%}"], res[f"precision@{r:.1%}"] = y[top].sum() / y.sum(), y[top].mean()
        results[blk] = (res, y, s, m)
        rep.log(f"{blk}: " + ", ".join(f"{k}={v:.4f}" for k, v in res.items()))
    rate_star, f1_valid = best_rate_by_f1(results["valid"][1], results["valid"][2], ALERT_RATES)
    _, y_te, s_te, m_te = results["test"]
    f1_test = f1_at_alert_rate(y_te, s_te, rate_star)
    rep.log(f"F1 (laundering class): alert rate chosen on validation = {rate_star:.2%} (valid F1 {f1_valid:.4f}); "
            f"test F1 at that rate = {f1_test:.4f}")
    rep.log("reference (IBM paper, HI-Small, their split): GIN 28.7 %, PNA 56.8 %, graph features + LightGBM 62.9 %")
    groups = df.loc[m_te, "from_entity_id"].astype("string").fillna("NA").to_numpy()
    boot = cluster_bootstrap(groups, lambda idx: float(average_precision_score(y_te[idx], s_te[idx])), n_boot=N_BOOT)
    rep.log(f"test PR-AUC {average_precision_score(y_te, s_te):.4f}, 95 % interval by sender entity "
            f"[{np.quantile(boot, 0.025):.4f}, {np.quantile(boot, 0.975):.4f}] ({N_BOOT} resamples)")

    # -------------------------------------------------------------------------------------------- 7. by pattern
    rep.section("7. Test recall by laundering pattern (alert rates 0.5 % and chosen rate)")
    te = df.loc[m_te, [TARGET, "pattern_type", "rule_score"]].copy()
    te["pattern"] = te["pattern_type"].astype("string").fillna("<no documented pattern>")
    for r in (0.005, rate_star):
        k = max(1, int(np.floor(r * len(te))))
        flagged = np.zeros(len(te), dtype=bool)
        flagged[np.argsort(-te["rule_score"].to_numpy(), kind="stable")[:k]] = True
        te[f"flagged_{r:.2%}"] = flagged
    tab = te[te[TARGET] == 1].groupby("pattern").agg(
        laundering=(TARGET, "size"), **{f"recall@{r:.2%}": (f"flagged_{r:.2%}", "mean") for r in (0.005, rate_star)})
    rep.log(fmt(tab.sort_values("laundering", ascending=False)))
    fl = flags.loc[m_te & (df[TARGET] == 1).to_numpy()]
    rep.log("share of test laundering where each rule fires: " +
            ", ".join(f"{r} {pct(fl[r].mean())}" for r in RULES))

    fig, ax = plt.subplots(figsize=(8, 3.8))
    tb = tab.sort_values(f"recall@{0.005:.2%}")
    ax.barh(tb.index, 100 * tb[f"recall@{0.005:.2%}"], color="#4C72B0")
    for yv, (rv, n) in enumerate(zip(100 * tb[f"recall@{0.005:.2%}"], tb["laundering"], strict=True)):
        ax.text(rv, yv, f"  {rv:.1f} % of {n}", va="center", fontsize=8)
    ax.set_xlim(0, max(10, 100 * tb[f"recall@{0.005:.2%}"].max() * 1.4))
    ax.set_xlabel("Recall on test when 0.5 % of transactions are flagged (%)")
    ax.set_title("Typology rules: test recall by laundering pattern")
    fig.tight_layout()
    fig.savefig(repo_path(FIG_DIR) / "p2b_02_rules_by_pattern.png", dpi=130)
    plt.close(fig)

    # -------------------------------------------------------------------------------------------- 8. output
    rep.section("8. Output")
    out = pd.concat([df, feats, flags.add_prefix("rule_")], axis=1)
    out.to_parquet(repo_path(OUT_TABLE), index=False)
    rep.log(f"{OUT_TABLE}: {len(out):,} rows x {out.shape[1]} columns")
    rep.log(f"run time: {time.time() - t0:,.0f} s")
    rep.save()


if __name__ == "__main__":
    main()
