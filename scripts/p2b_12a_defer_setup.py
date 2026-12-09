"""Project 2B, step 12a on HI-Medium: where is the detection model reliable? Model card, past-case memory, and
learning to defer on ALL the test alerts, without any LLM (free).

Run from the repository root (after step 7a):
    uv run --extra aml --extra agent python scripts/p2b_12a_defer_setup.py
Reads:   data/interim/medium/models/p2b_06_final.joblib, lgbm_eval.parquet, aml_all_base.parquet,
         alerts_valid.parquet, alerts_test.parquet
Writes:  data/interim/medium/agent/alert_vectors.parquet    SHAP vector of every alert (no label)
         data/interim/medium/agent/past_cases_bank.parquet  validation alerts WITH outcome and typology (the memory)
         data/interim/medium/agent/defer_features.parquet   per alert: past-case features, second-stage probability
         knowledge/model_card/lightgbm_model_card.md        the model card (validation aggregates only)
         reports/p2b_12a_defer_setup_medium.txt

Why: an expert (the agent, a human) is worth calling where the model is NOT reliable. "Learning to defer" (Madras et
al. 2018; Mozannar and Sontag 2020) learns that routing. With a calibrated probability q and explicit costs, the
optimal rule is known in closed form (Chow 1970): close if 10 q is the smallest cost, escalate if 1 - q is, send to a
human (cost 0.5) otherwise. So the only way to route better is a better q: this script asks whether past outcomes
(similar alerts, alerts on the same accounts) give a better q than the model's own calibrated probability.

Sections (everything fitted on VALIDATION alerts, evaluated on ALL test alerts):
 1. SHAP vectors of all alerts and the past-case bank (validation alerts with outcome, typology).
 2. The model card: calibration by band, recall per typology (all validation laundering payments), reasons that are as
    frequent in false alerts as in true ones. Same tables on test, for the report only (does the card transfer?).
 3. Past outcomes as information: base rate of the k nearest past alerts in SHAP space, history of the same accounts;
    second-stage models on top of the calibrated probability; test AUC, log loss, Brier, bootstrap intervals.
 4. Learning to defer: Chow's rule with the calibrated probability vs the second-stage probability, the step-8 band
    and "everything automatic", cost per alert on all test alerts (real mix), with bootstrap intervals.
"""

from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from fincrime.agent.past_cases import PastCaseBank, band_table, build_model_card, reason_table
from fincrime.aml import model_features as mf
from fincrime.aml.data import TARGET
from fincrime.common.config import load_yaml, repo_path
from fincrime.common.report import TextReport

COSTS = {"wrong_close": 10.0, "wrong_escalate": 1.0, "human": 0.5}  # same relative costs as p2b_07d (our assumption)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def alert_vectors(interim, bundle: dict, tx_ids: list[int]) -> pd.DataFrame:
    """SHAP contributions (log-odds, one column per feature, base value dropped) of the given alerts."""
    model, cats, feats = bundle["model"], bundle["categories"], bundle["features"]
    x = ds.dataset(str(interim / "lgbm_eval.parquet"), format="parquet", partitioning="hive").to_table(
        columns=["tx_id", *feats], filter=ds.field("tx_id").isin(tx_ids)).to_pandas()  # fmt: skip
    c = model.predict(mf.to_lgbm_frame(x, feats, cats), pred_contrib=True)[:, : len(feats)]
    return pd.concat([x[["tx_id"]].reset_index(drop=True),
                      pd.DataFrame(c, columns=[f"v_{f}" for f in feats]).astype("float32")], axis=1)  # fmt: skip


def chow(q: np.ndarray) -> np.ndarray:
    """Optimal action under calibrated q: 0 = close, 1 = escalate, 2 = human (Chow's rule with our costs)."""
    cost = np.c_[COSTS["wrong_close"] * q, COSTS["wrong_escalate"] * (1 - q), np.full(len(q), COSTS["human"])]
    return cost.argmin(axis=1)


def realised(action: np.ndarray, y: np.ndarray) -> dict[str, float]:
    wc = (action == 0) & (y == 1)
    we = (action == 1) & (y == 0)
    auto = action != 2
    cost = COSTS["wrong_close"] * wc + COSTS["wrong_escalate"] * we + COSTS["human"] * (action == 2)
    return {"to_human": float((action == 2).mean()), "wrong_close": int(wc.sum()), "wrong_escalate": int(we.sum()),
            "auto_accuracy": float(((action == y) & auto).sum() / max(auto.sum(), 1)), "cost_per_alert": cost.mean(),
            "_cost": cost}  # fmt: skip


def boot_ci(d: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def auc_ci(y: np.ndarray, a: np.ndarray, b: np.ndarray, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng, d = np.random.default_rng(seed), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d.append(roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]))
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def past_outcomes_and_defer(rep: TextReport, al: pd.DataFrame, vec: pd.DataFrame, bank: pd.DataFrame,
                            d: dict) -> pd.DataFrame:  # fmt: skip
    """Sections 3 and 4 (in memory, testable): returns the per-alert features and second-stage probability."""
    fmt = lambda v: f"{v:.3f}"  # noqa: E731
    # -------------------------------------------------------------------------------------------- 3. past outcomes
    rep.section("3. Do past outcomes carry information beyond the calibrated probability?")
    pcb = PastCaseBank(bank, vec, d["outcome_delay_hours"], d["k_similar"])
    t1 = time.time()
    feats_rows = [pcb.features(r.alert_id, r.timestamp, [r.from_key, r.to_key], d["k_rate"])
                  for r in al.itertuples()]  # fmt: skip
    pf = pd.DataFrame(feats_rows, index=al.index)
    df = pd.concat([al[["alert_id", "block", "probability", "eval_is_laundering"]], pf], axis=1)
    df["y"] = df["eval_is_laundering"].astype(int)
    df["knn_missing"] = df["knn_rate"].isna().astype(float)
    df["knn_rate"] = df["knn_rate"].fillna(0.5)
    df["lp"] = logit(df["probability"].to_numpy())
    df["same_any_confirmed"] = (df["same_confirmed"] > 0).astype(float)
    df["same_any_cleared"] = (df["same_cleared"] > 0).astype(float)
    rep.log(f"features computed in {time.time() - t1:,.0f} s (k = {d['k_rate']} nearest past alerts in SHAP space, "
            f"outcome delay {d['outcome_delay_hours']} h)")  # fmt: skip
    tr, te = df[df["block"] == "valid"], df[df["block"] == "test"]
    rep.log(f"test alerts with at least {d['k_rate']} past alerts available: "
            f"{(te['n_available'] >= d['k_rate']).mean():.1%}; with an earlier alert on the same accounts: "
            f"{((te['same_confirmed'] + te['same_cleared']) > 0).mean():.1%}")  # fmt: skip
    g = te.assign(prior=np.select([te["same_confirmed"] > 0, te["same_cleared"] > 0], ["confirmed before", "cleared before"],  # noqa: E501
                                  "no earlier alert"))  # noqa: E501  # fmt: skip
    rep.log("test: share of laundering by same-account history, and the model's mean probability")
    rep.log(g.groupby("prior").agg(alerts=("y", "size"), share_laundering=("y", "mean"),
                                   mean_probability=("probability", "mean")).to_string(float_format=fmt))  # fmt: skip
    vcols = [c for c in vec.columns if c.startswith("v_")]
    tr = tr.merge(vec, on="alert_id")
    te = te.merge(vec, on="alert_id")
    sets = {"A. calibrated probability (logit)": ["lp"],
            "B. A + base rate of similar past alerts": ["lp", "knn_rate", "knn_missing"],
            "C. A + same-account history": ["lp", "same_any_confirmed", "same_any_cleared"],
            "D. A + B + C": ["lp", "knn_rate", "knn_missing", "same_any_confirmed", "same_any_cleared"]}  # fmt: skip
    preds, out = {}, []
    y = te["y"].to_numpy()
    for name, cols in sets.items():
        m = LogisticRegression(C=1.0, max_iter=1000).fit(tr[cols], tr["y"])
        preds[name] = m.predict_proba(te[cols])[:, 1]
    gb_cols = ["lp", "knn_rate", "knn_missing", "same_any_confirmed", "same_any_cleared", *vcols]
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                        early_stopping=True, validation_fraction=0.2, random_state=0)  # fmt: skip
    preds["E. boosting on D + the SHAP vector"] = gb.fit(tr[gb_cols], tr["y"]).predict_proba(te[gb_cols])[:, 1]
    preds["(raw calibrated probability, no refit)"] = te["probability"].to_numpy()
    base = preds["A. calibrated probability (logit)"]
    for name, p in preds.items():
        lo, hi = auc_ci(y, base, p) if name.startswith(("B", "C", "D", "E")) else (np.nan, np.nan)
        out.append({"model (fitted on validation)": name, "test_auc": roc_auc_score(y, p),
                    "auc_gain_vs_A": roc_auc_score(y, p) - roc_auc_score(y, base), "gain_ci_low": lo, "gain_ci_high": hi,  # noqa: E501
                    "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)), "brier": brier_score_loss(y, p)})  # fmt: skip
    rep.log(f"test: {len(te):,} alerts, {y.mean():.1%} laundering")
    rep.log(pd.DataFrame(out).to_string(index=False, float_format=fmt))
    rep.log("reading: a gain whose 95 % interval excludes 0 means past outcomes tell something the model's probability "
            "does not; then an agent with the same memory has something to work with")  # fmt: skip
    df_out = pd.concat([tr[["alert_id", "probability", "knn_rate", "knn_missing", "same_confirmed", "same_cleared"]],
                        te[["alert_id", "probability", "knn_rate", "knn_missing", "same_confirmed", "same_cleared"]]])
    m_d = LogisticRegression(C=1.0, max_iter=1000).fit(tr[sets["D. A + B + C"]], tr["y"])
    df_out["q_second_stage"] = np.r_[m_d.predict_proba(tr[sets["D. A + B + C"]])[:, 1],
                                     m_d.predict_proba(te[sets["D. A + B + C"]])[:, 1]]  # fmt: skip
    rep.log("coefficients of model D (standardised inputs would differ; signs are what matter): "
            + ", ".join(f"{c} {w:+.2f}" for c, w in zip(sets["D. A + B + C"], m_d.coef_[0], strict=True)))  # fmt: skip

    # -------------------------------------------------------------------------------------------- 4. defer
    rep.section("4. Learning to defer on all test alerts: who decides, the model or a human?")
    rep.log(f"costs (relative, our assumption): wrong closure {COSTS['wrong_close']}, wrong escalation "
            f"{COSTS['wrong_escalate']}, human review {COSTS['human']} (the human is assumed right)")  # fmt: skip
    rep.log("Chow's rule: with a calibrated q, close if 10 q < min(1 - q, 0.5), escalate if 1 - q < min(10 q, 0.5), "
            "else a human: here human when 0.05 < q < 0.5, i.e. no tuning at all")  # fmt: skip
    p = te["probability"].to_numpy()
    pol = {"everything automatic (escalate if p >= 0.5)": np.where(p >= 0.5, 1, 0),
           "step-8 band 0.20-0.60 (chosen on 60 test cases)": np.select([p <= 0.2, p >= 0.6], [0, 1], 2),
           "Chow on the calibrated probability": chow(p),
           "Chow on model D (past outcomes)": chow(preds["D. A + B + C"]),
           "Chow on model E (boosting)": chow(preds["E. boosting on D + the SHAP vector"])}  # fmt: skip
    res, out = {}, []
    for name, act in pol.items():
        res[name] = realised(act, y)
        out.append({"policy": name, **{k: v for k, v in res[name].items() if k != "_cost"}})
    rep.log(pd.DataFrame(out).to_string(index=False, float_format=fmt))
    ref = res["Chow on the calibrated probability"]["_cost"]
    for name in ("Chow on model D (past outcomes)", "Chow on model E (boosting)", "everything automatic (escalate if p >= 0.5)"):  # noqa: E501
        diff = res[name]["_cost"] - ref
        lo, hi = boot_ci(diff)
        rep.log(f"{name} minus Chow on the probability: {diff.mean():+.4f} per alert, 95 % interval [{lo:+.4f}, {hi:+.4f}]")  # noqa: E501
    rep.log("reading: the human share is set by the costs, not tuned; a better second-stage q lowers the cost only if "
            "its interval excludes 0")  # fmt: skip
    return df_out


def main() -> None:
    rep = TextReport("p2b_12a_defer_setup_medium")
    t0 = time.time()
    interim = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"])
    cfg = load_yaml("configs/agent.yaml")
    d = cfg["defer"]
    mcfg = load_yaml("configs/model_aml.yaml")
    agent_dir = interim / "agent"
    fmt = lambda v: f"{v:.3f}"  # noqa: E731
    pd.set_option("display.width", 250)

    # -------------------------------------------------------------------------------------------- 1. vectors, bank
    rep.section("1. SHAP vectors of all alerts, and the past-case bank (validation alerts with outcomes)")
    bundle = joblib.load(interim / "models" / "p2b_06_final.joblib")
    alerts = []
    for f, prefix, block in (("alerts_valid.parquet", "V-", "valid"), ("alerts_test.parquet", "T-", "test")):
        a = pd.read_parquet(interim / f)
        alerts.append(a.assign(alert_id=prefix + a["tx_id"].astype(str), block=block))
    al = pd.concat(alerts, ignore_index=True)
    al["timestamp"] = pd.to_datetime(al["timestamp"])
    vec = alert_vectors(interim, bundle, al["tx_id"].astype(int).tolist())
    vec = al[["tx_id", "alert_id"]].merge(vec, on="tx_id", validate="one_to_one").drop(columns="tx_id")
    vec.to_parquet(agent_dir / d["vectors_file"], index=False)
    va = al[al["block"] == "valid"]
    bank = pd.DataFrame({"alert_id": va["alert_id"], "timestamp": va["timestamp"], "from_key": va["from_key"],
                         "to_key": va["to_key"], "amount_usd": va["amount_usd"], "payment_format": va["payment_format"],
                         "probability": va["probability"], "reasons": va["reasons"],
                         "outcome": va["eval_is_laundering"].astype(int),
                         "typology": va["eval_pattern_type"].where(va["eval_is_laundering"] == 1)})  # fmt: skip
    bank.to_parquet(agent_dir / d["bank_file"], index=False)
    for block, g in al.groupby("block"):
        rep.log(f"{block}: {len(g):,} alerts, {g['timestamp'].min():%Y-%m-%d %H:%M} to "
                f"{g['timestamp'].max():%Y-%m-%d %H:%M}, laundering {g['eval_is_laundering'].mean():.1%}")  # fmt: skip
    rep.log(f"{len(vec.columns) - 1} SHAP columns per alert (log-odds contribution of each feature)")
    rep.log("the bank holds outcomes of VALIDATION alerts only; test alerts only query it (their labels are never read "
            "before section 3's evaluation)")  # fmt: skip

    # -------------------------------------------------------------------------------------------- 2. model card
    rep.section("2. The model card (validation only), and whether it transfers to test")
    edges = tuple(d["band_edges"])
    cards = {}
    for block, g in al.groupby("block"):
        cards[block] = band_table(g["eval_is_laundering"].to_numpy(), g["probability"].to_numpy(), edges)
        rep.log(f"{block}: share of laundering by probability band")
        rep.log(cards[block].to_string(index=False, float_format=fmt))
    rep.log("caution: the isotonic calibrator of step 6 was fitted on the validation block, so validation bands are "
            "calibrated by construction; the test table is the honest check")  # fmt: skip
    # recall per typology on ALL validation laundering payments
    model, cats, feats = bundle["model"], bundle["categories"], bundle["features"]
    scorer = {"final": (feats, lambda b: model.predict_proba(mf.to_lgbm_frame(b, feats, cats))[:, 1])}
    sv = mf.score_parquet(str(interim / "lgbm_eval.parquet"), ["tx_id"], scorer, mcfg["score_batch_size"],
                          where={"block": "valid"})  # fmt: skip
    # labels are not in lgbm_eval (features only): the laundering payments of the validation block and their pattern
    # come from aml_all_base, as in step 6
    lab = ds.dataset(str(interim / "aml_all_base.parquet"), format="parquet").to_table(
        columns=["tx_id", "pattern_type"],
        filter=(ds.field("block") == "valid") & (ds.field(TARGET) == 1)).to_pandas()  # fmt: skip
    pos = sv.merge(lab, on="tx_id", validate="one_to_one")
    pos["typology"] = pos["pattern_type"].fillna("no documented pattern")
    pos["alerted"] = pos["score_final"] >= bundle["score_cutoff"]
    typ = (pos.groupby("typology").agg(laundering_payments=("alerted", "size"), share_alerted=("alerted", "mean"))
           .reset_index().sort_values("share_alerted"))  # fmt: skip
    rep.log(f"validation: {len(pos):,} laundering payments; share alerted per typology (recall at the cut-off):")
    rep.log(typ.to_string(index=False, float_format=fmt))
    reasons = reason_table(va["reasons"], va["eval_is_laundering"].to_numpy())
    rep.log("reasons among the top 5, true vs false validation alerts:")
    rep.log(reasons.to_string(index=False, float_format=fmt))
    period = f"validation period {va['timestamp'].min():%Y-%m-%d} to {va['timestamp'].max():%Y-%m-%d}"
    card = build_model_card(cards["valid"], typ[typ["laundering_payments"] >= 20], reasons,
                            float(va["eval_is_laundering"].mean()), len(va), period)  # fmt: skip
    path = repo_path(d["model_card"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(card + "\n", encoding="utf-8")
    rep.log(f"model card written to {d['model_card']} ({len(card.split())} words):")
    rep.log(card)

    df_out = past_outcomes_and_defer(rep, al, vec, bank, d)
    df_out.to_parquet(agent_dir / "defer_features.parquet", index=False)
    rep.log(f"run time: {time.time() - t0:,.0f} s")
    rep.save()


if __name__ == "__main__":
    main()
