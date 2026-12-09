"""Project 2B, step 12b on HI-Medium: does telling the agent where the model is reliable help, and when should the
agent's opinion change the routing? Reads the existing runs (free).

Run from the repository root (after p2b_12a and the step-12 runs of p2b_07b, see the step-12 commands):
    uv run --extra aml --extra agent python scripts/p2b_12b_defer_agents.py
Reads:   data/interim/medium/agent/runs/*.jsonl, labels.parquet, defer_features.parquet
Writes:  reports/p2b_12b_defer_agents_medium.txt

Sections:
 1. The variants on the same 120 test cases (test + test2): v2, v2 + model card, v2 + past cases, both. Accuracy,
    real mix, paired McNemar vs v2, AUC and calibration of the confidence, anchoring on the score, tool use.
 2. Complementarity, as in 07d section 4, with an honest baseline for the memory: does the agent add information
    beyond (calibrated probability) and beyond (probability + the past-outcome features of 12a)?
 3. Learning to defer with the agent as a cheap expert: on 200 validation alerts at the real mix (split l2d), learn
    q = P(laundering | probability, agent confidence); route the 120 test cases with Chow's rule (real-mix weights);
    compare with Chow on the probability alone and on the second-stage q of 12a. Per variant that has l2d runs.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict

from fincrime.common.config import load_yaml, repo_path
from fincrime.common.report import TextReport

REAL_SHARE = 0.591
COSTS = {"wrong_close": 10.0, "wrong_escalate": 1.0, "human": 0.5}
MODEL, MODE = "claude-sonnet-5-5", "agent"
VARIANTS = ["v2", "v2_card", "v2_past", "v2_card_past"]


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def mcnemar(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    x, z = int((a & ~b).sum()), int((~a & b).sum())
    return x, z, (binomtest(x, x + z, 0.5).pvalue if x + z else 1.0)


def chow(q: np.ndarray) -> np.ndarray:
    cost = np.c_[COSTS["wrong_close"] * q, COSTS["wrong_escalate"] * (1 - q), np.full(len(q), COSTS["human"])]
    return cost.argmin(axis=1)


def weighted_cost(action: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Cost per alert at the REAL mix: the 120 cases are 50/50, so each positive weighs 0.591/0.5, each negative
    0.409/0.5."""
    w = np.where(y == 1, REAL_SHARE / y.mean(), (1 - REAL_SHARE) / (1 - y.mean()))
    c = (COSTS["wrong_close"] * ((action == 0) & (y == 1)) + COSTS["wrong_escalate"] * ((action == 1) & (y == 0))
         + COSTS["human"] * (action == 2))  # fmt: skip
    auto = action != 2
    return {"to_human": float(np.average(action == 2, weights=w)),
            "auto_accuracy": float(np.average((action == y)[auto], weights=w[auto])) if auto.any() else np.nan,
            "cost_per_alert": float(np.average(c, weights=w))}  # fmt: skip


def load_runs(agent_dir) -> pd.DataFrame:
    rows = []
    for path in sorted((agent_dir / "runs").glob(f"*_{MODEL}_{MODE}_*.jsonl")):
        split, _, _, *tag = path.stem.split("_")
        tag = "_".join(tag)
        if tag not in VARIANTS:
            continue
        for line in path.open(encoding="utf-8"):
            r = json.loads(line)
            rp = r.get("report") or {}
            tools = [c["tool"] for c in r.get("tool_calls") or []]
            rows.append({"split": split, "tag": tag, "alert_id": r["alert_id"], "ok": r["status"] == "ok",
                         "escalate": int(rp.get("recommendation") == "escalate"), "confidence": rp.get("confidence"),
                         "typology": rp.get("typology"), "n_tools": len(tools),
                         "past_calls": tools.count("find_past_cases"), "usd": None})  # fmt: skip
    df = pd.DataFrame(rows)
    df = df[df["ok"]].drop_duplicates(["split", "tag", "alert_id"], keep="last")
    df["confidence"] = df["confidence"].astype(float)
    return df


def main() -> None:
    rep = TextReport("p2b_12b_defer_agents_medium")
    t0 = time.time()
    interim = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"])
    agent_dir = interim / "agent"
    labels = pd.read_parquet(agent_dir / "labels.parquet")
    feat = pd.read_parquet(agent_dir / "defer_features.parquet")
    runs = load_runs(agent_dir).merge(labels, on="alert_id").merge(feat, on="alert_id")
    runs["y"] = runs["eval_is_laundering"].astype(int)
    runs["right"] = runs["escalate"] == runs["y"]
    fmt = lambda v: f"{v:.3f}"  # noqa: E731
    pd.set_option("display.width", 250)
    test = runs[runs["split"].isin(["test", "test2"])]
    present = [v for v in VARIANTS if (test["tag"] == v).any()]
    rep.log(f"runs found ({MODEL}, {MODE}): " + ", ".join(
        f"{s}/{t}: {n}" for (s, t), n in runs.groupby(["split", "tag"]).size().items()))  # fmt: skip

    # -------------------------------------------------------------------------------------------- 1. variants
    rep.section("1. Variants on the same test cases (test + test2)")
    piv = test.pivot_table(index="alert_id", columns="tag", values="right", aggfunc="first")
    common = piv.dropna().index
    rep.log(f"{len(common)} cases with a valid report in every variant present ({present})")
    t = test[test["alert_id"].isin(common)]
    ref = t[t["tag"] == "v2"].set_index("alert_id")
    out = []
    for v in present:
        g = t[t["tag"] == v].set_index("alert_id").loc[common]
        y, e, c = g["y"].to_numpy(), g["escalate"].to_numpy(), g["confidence"].to_numpy()
        rec, spec = e[y == 1].mean(), 1 - e[y == 0].mean()
        b, cc, pv = mcnemar(g["right"].to_numpy(), ref.loc[common, "right"].to_numpy())
        out.append({"variant": v, "n": len(g), "accuracy": g["right"].mean(), "recall": rec, "specificity": spec,
                    "real_mix_acc": REAL_SHARE * rec + (1 - REAL_SHARE) * spec, "auc_conf": roc_auc_score(y, c),
                    "brier": np.mean((c - y) ** 2), "corr_conf_prob": np.corrcoef(c, g["probability"])[0, 1],
                    "right_only_this": b, "right_only_v2": cc, "mcnemar_p_vs_v2": pv,
                    "tools_per_case": g["n_tools"].mean(), "share_calling_past": (g["past_calls"] > 0).mean()})
    y0 = ref.loc[common, "y"].to_numpy()
    p0 = ref.loc[common, "probability"].to_numpy()
    lg = (p0 >= 0.5).astype(int)
    out.append({"variant": "LightGBM >= 0.5", "n": len(common), "accuracy": (lg == y0).mean(),
                "recall": lg[y0 == 1].mean(), "specificity": 1 - lg[y0 == 0].mean(),
                "real_mix_acc": REAL_SHARE * lg[y0 == 1].mean() + (1 - REAL_SHARE) * (1 - lg[y0 == 0].mean()),
                "auc_conf": roc_auc_score(y0, p0), "brier": np.mean((p0 - y0) ** 2)})  # fmt: skip
    rep.log(pd.DataFrame(out).to_string(index=False, float_format=fmt))
    rep.log("reference noise (07d): two identical v2 runs change 4 verdicts out of 60")

    # -------------------------------------------------------------------------------------------- 2. complementarity
    rep.section("2. Does the agent add information? Leave-one-out logistic on the same cases")
    out = []
    for v in present:
        g = t[t["tag"] == v].set_index("alert_id").loc[common]
        y = g["y"].to_numpy()
        base_p = np.c_[logit(g["probability"])]
        base_m = np.c_[base_p, g["knn_rate"], g["knn_missing"], g["same_confirmed"] > 0, g["same_cleared"] > 0]
        for bname, xb in (("probability", base_p), ("probability + past outcomes", base_m)):
            xa = np.c_[xb, g["confidence"]]
            loo = LeaveOneOut()
            pb = cross_val_predict(LogisticRegression(max_iter=1000), xb, y, cv=loo, method="predict_proba")[:, 1]
            pa = cross_val_predict(LogisticRegression(max_iter=1000), xa, y, cv=loo, method="predict_proba")[:, 1]
            mb = LogisticRegression(C=1e6, max_iter=1000).fit(xb, y)
            ma = LogisticRegression(C=1e6, max_iter=1000).fit(xa, y)
            lr = 2 * (log_loss(y, mb.predict_proba(xb)[:, 1], normalize=False)
                      - log_loss(y, ma.predict_proba(xa)[:, 1], normalize=False))  # fmt: skip
            out.append({"variant": v, "baseline": bname, "auc_baseline": roc_auc_score(y, pb),
                        "auc_with_agent": roc_auc_score(y, pa), "gain": roc_auc_score(y, pa) - roc_auc_score(y, pb),
                        "lr_test_p": float(chi2.sf(max(lr, 0), 1))})  # fmt: skip
    rep.log(pd.DataFrame(out).to_string(index=False, float_format=fmt))
    rep.log("reading: for v2_past the fair baseline is 'probability + past outcomes': the agent saw the same memory, "
            "so it adds something only if it beats a logistic regression that had it too")  # fmt: skip

    # -------------------------------------------------------------------------------------------- 3. defer
    rep.section("3. Learning to defer with the agent as a cheap expert (learned on l2d, tested on test + test2)")
    rep.log(f"costs: wrong closure {COSTS['wrong_close']}, wrong escalation {COSTS['wrong_escalate']}, human "
            f"{COSTS['human']}; the agent's own cost (a few cents vs tens of dollars for a review) is neglected")  # fmt: skip  # noqa: E501
    out = []
    l2d = runs[runs["split"] == "l2d"]
    for v in present:
        tr = l2d[l2d["tag"] == v]
        g = t[t["tag"] == v].set_index("alert_id").loc[common]
        y = g["y"].to_numpy()
        if v == present[0]:
            out.append({"variant": "-", "router": "Chow on the calibrated probability",
                        **weighted_cost(chow(g["probability"].to_numpy()), y)})
            out.append({"variant": "-", "router": "Chow on the 12a second stage (past outcomes, no agent)",
                        **weighted_cost(chow(g["q_second_stage"].to_numpy()), y)})  # fmt: skip
            out.append({"variant": "-", "router": "everything automatic, LightGBM >= 0.5",
                        **weighted_cost((g["probability"].to_numpy() >= 0.5).astype(int), y)})
        out.append({"variant": v, "router": "everything automatic, agent decision",
                    **weighted_cost(g["escalate"].to_numpy(), y)})  # fmt: skip
        if len(tr) < 50:
            rep.log(f"{v}: {len(tr)} l2d runs, not enough to learn the router (needs the l2d split)")
            continue
        x_tr = np.c_[logit(tr["probability"]), tr["confidence"]]
        m = LogisticRegression(max_iter=1000).fit(x_tr, tr["y"])
        q = m.predict_proba(np.c_[logit(g["probability"]), g["confidence"]])[:, 1]
        rep.log(f"{v}: router fitted on {len(tr)} l2d alerts ({tr['y'].mean():.0%} laundering): "
                f"coef logit(prob) {m.coef_[0][0]:+.2f}, agent confidence {m.coef_[0][1]:+.2f}")  # fmt: skip
        out.append({"variant": v, "router": "Chow on q(probability, agent confidence)", **weighted_cost(chow(q), y)})
    rep.log(pd.DataFrame(out).to_string(index=False, float_format=fmt))
    rep.log("reading: weighted to the real mix (59 % laundering). If the agent's confidence carries information the "
            "probability lacks, the router that uses it sends fewer cases to humans or makes fewer costly mistakes")  # fmt: skip  # noqa: E501
    rep.log(f"run time: {time.time() - t0:,.0f} s")
    rep.save()


if __name__ == "__main__":
    main()
