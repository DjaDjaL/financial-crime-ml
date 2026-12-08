"""Project 2B, steps 7-9 revisited: the analyses we went through too fast, on the runs that already exist (no API call).

Run from the repository root (after the runs of p2b_07b; free):
    uv run --extra aml --extra agent python scripts/p2b_07d_deep_dive.py
Reads:   data/interim/medium/agent/runs/*.jsonl, labels.parquet, alerts_valid.parquet, alerts_test.parquet
Writes:  reports/p2b_07d_deep_dive_medium.txt

Sections:
 1. Real-mix accuracy. Our cases are balanced 30/30, but among real alerts 59 % are laundering. Accuracy at the real
    mix = 0.59 x recall + 0.41 x specificity, for every configuration and LightGBM.
 2. Paired tests between agent configurations (not only against LightGBM): v2 vs RAG, no score, +48 h, LangGraph...
    with the run-to-run noise as reference (v2 vs v2_rerun).
 3. Error analysis of the main agent (Sonnet, agent mode, v2) on all its test cases: recall per laundering pattern,
    by LightGBM probability band, by number of tool calls; calibration of the agent's stated confidence.
 4. Does the agent add information beyond the LightGBM score? A logistic regression on (LightGBM probability, agent
    confidence), evaluated leave-one-out, against LightGBM alone; likelihood-ratio test; for the agent with and
    without the score shown.
 5. Self-consistency: three runs of the same agent (v2, v2_rerun, v2_lg): where do they disagree, and does a
    majority vote or an averaged confidence beat a single run?
 6. Human-in-the-loop policy chosen honestly: a confidence band is chosen on the first test sample with an explicit
    cost (wrong closure 10, wrong escalation 1, human review 0.5) and evaluated on the fresh sample; routing by the
    agent's confidence vs by the LightGBM probability.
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

REAL_SHARE = 0.591  # share of laundering among the LightGBM test alerts (step 6)
MAIN = ("claude-sonnet-5-5", "agent", "v2")  # the retained configuration
COSTS = {"wrong_close": 10.0, "wrong_escalate": 1.0, "human": 0.5}  # relative units, our assumption


def parse_name(stem: str) -> tuple[str, str, str, str]:
    split, model, mode, *tag = stem.split("_")
    return split, model, mode, "_".join(tag) or "v1"


def mcnemar(right_a: np.ndarray, right_b: np.ndarray) -> tuple[int, int, float]:
    b, c = int((right_a & ~right_b).sum()), int((~right_a & right_b).sum())
    return b, c, (binomtest(b, b + c, 0.5).pvalue if b + c else 1.0)


def real_mix_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    rec = pred[y == 1].mean() if (y == 1).any() else np.nan
    spec = 1 - pred[y == 0].mean() if (y == 0).any() else np.nan
    return REAL_SHARE * rec + (1 - REAL_SHARE) * spec


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def auc_diff_ci(y: np.ndarray, a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95 % bootstrap interval of AUC(b) - AUC(a), resampling cases (paired)."""
    rng, d = np.random.default_rng(seed), []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            d.append(roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]))
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main() -> None:
    rep = TextReport("p2b_07d_deep_dive_medium")
    t0 = time.time()
    interim = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"])
    agent_dir = interim / "agent"
    labels = pd.read_parquet(agent_dir / "labels.parquet")
    probs = []
    for f, prefix in (("alerts_valid.parquet", "V-"), ("alerts_test.parquet", "T-")):
        a = pd.read_parquet(interim / f, columns=["tx_id", "probability"])
        probs.append(pd.DataFrame({"alert_id": prefix + a["tx_id"].astype(str), "probability": a["probability"]}))
    prob = pd.concat(probs, ignore_index=True)
    rows = []
    for path in sorted((agent_dir / "runs").glob("*.jsonl")):
        split, model, mode, tag = parse_name(path.stem)
        if model == "dry-run":
            continue
        for line in path.open(encoding="utf-8"):
            r = json.loads(line)
            rp = r.get("report") or {}
            rows.append({"split": split, "model": model, "mode": mode, "tag": tag, "alert_id": r["alert_id"],
                         "ok": r["status"] == "ok", "escalate": int(rp.get("recommendation") == "escalate"),
                         "confidence": rp.get("confidence", np.nan), "n_tools": len(r.get("tool_calls") or []),
                         "llm_calls": r.get("llm_calls", np.nan)})  # fmt: skip
    runs = pd.DataFrame(rows).merge(labels, on="alert_id").merge(prob, on="alert_id")
    runs = runs[runs["ok"]].drop_duplicates(["split", "model", "mode", "tag", "alert_id"], keep="last")
    runs["y"] = runs["eval_is_laundering"].astype(int)
    runs["right"] = runs["escalate"] == runs["y"]
    runs["config"] = runs["model"].str.replace("claude-", "") + ", " + runs["mode"] + ", " + runs["tag"]
    fmt = lambda v: f"{v:.3f}"  # noqa: E731
    pd.set_option("display.width", 250)

    # -------------------------------------------------------------------------------------------- 1. real mix
    rep.section("1. Accuracy at the real mix of alerts (59 % laundering) vs balanced 30/30")
    out = []
    for split in ("test", "test2"):
        s = runs[runs["split"] == split]
        if s.empty:
            continue
        ids = s.drop_duplicates("alert_id").set_index("alert_id")
        y, p = ids["y"].to_numpy(), ids["probability"].to_numpy()
        lgb = (p >= 0.5).astype(int)
        out.append({"split": split, "config": "LightGBM >= 0.5", "n": len(y), "balanced_acc": (lgb == y).mean(),
                    "recall": lgb[y == 1].mean(), "specificity": 1 - lgb[y == 0].mean(),
                    "real_mix_acc": real_mix_accuracy(y, lgb)})  # fmt: skip
        for cfg_name, g in s.groupby("config"):
            if len(g) < len(ids):
                continue
            yy, pr = g["y"].to_numpy(), g["escalate"].to_numpy()
            out.append({"split": split, "config": cfg_name, "n": len(g), "balanced_acc": (pr == yy).mean(),
                        "recall": pr[yy == 1].mean(), "specificity": 1 - pr[yy == 0].mean(),
                        "real_mix_acc": real_mix_accuracy(yy, pr)})  # fmt: skip
    rep.log(pd.DataFrame(out).to_string(index=False, float_format=fmt))
    rep.log("real_mix_acc = 0.591 x recall + 0.409 x specificity: what a day of real alerts would see. A config that "
            "escalates more gains here, one that closes more loses")  # fmt: skip

    # -------------------------------------------------------------------------------------------- 2. paired tests
    rep.section("2. Paired tests between agent configurations on the same cases (exact McNemar)")
    out = []
    for split in ("dev", "test", "test2"):
        s = runs[runs["split"] == split]
        ref = s[(s["model"] == MAIN[0]) & (s["mode"] == MAIN[1]) & (s["tag"] == MAIN[2])].set_index("alert_id")
        if ref.empty:
            continue
        for cfg_name, g in s.groupby("config"):
            g = g.set_index("alert_id")
            common = ref.index.intersection(g.index)
            if cfg_name == ", ".join([MAIN[0].replace("claude-", ""), *MAIN[1:]]) or len(common) < 10:
                continue
            b, c, p = mcnemar(g.loc[common, "right"].to_numpy(), ref.loc[common, "right"].to_numpy())
            out.append({"split": split, "config_vs_v2": cfg_name, "n": len(common),
                        "acc_config": g.loc[common, "right"].mean(), "acc_v2": ref.loc[common, "right"].mean(),
                        "right_only_config": b, "right_only_v2": c, "mcnemar_p": p,
                        "verdicts_changed": int((g.loc[common, "escalate"] != ref.loc[common, "escalate"]).sum())})  # fmt: skip  # noqa: E501
    if out:
        rep.log(pd.DataFrame(out).to_string(index=False, float_format=fmt))
    rep.log("verdicts_changed of 'v2_rerun' is the noise floor: a variant changing about as many verdicts is "
            "indistinguishable from re-running the same agent")  # fmt: skip

    # -------------------------------------------------------------------------------------------- 3. errors
    rep.section("3. Error analysis of the main agent (Sonnet, agent mode, v2), all test cases")
    m = runs[(runs["model"] == MAIN[0]) & (runs["mode"] == MAIN[1]) & (runs["tag"] == MAIN[2])
             & runs["split"].isin(["test", "test2"])].drop_duplicates("alert_id").copy()  # fmt: skip
    m["lgb_right"] = (m["probability"] >= 0.5).astype(int) == m["y"]
    rep.log(f"{len(m)} cases ({int(m['y'].sum())} laundering)")
    lau = m[m["y"] == 1].copy()
    lau["pattern"] = lau["eval_pattern_type"].fillna("NO PATTERN")
    rep.log("recall per laundering pattern (agent vs LightGBM >= 0.5):")
    rep.log(lau.groupby("pattern").agg(n=("y", "size"), agent_recall=("escalate", "mean"),
                                       lgbm_recall=("lgb_right", "mean")).sort_values("n", ascending=False)
            .to_string(float_format=fmt))  # fmt: skip
    m["prob_band"] = pd.cut(m["probability"], [0, 0.5, 0.8, 0.95, 1.0], include_lowest=True)
    rep.log("by LightGBM probability band:")
    rep.log(m.groupby("prob_band", observed=True).agg(n=("y", "size"), laundering=("y", "mean"),
                                                      agent_acc=("right", "mean"), agent_escalates=("escalate", "mean"),
                                                      lgbm_acc=("lgb_right", "mean")).to_string(float_format=fmt))  # fmt: skip  # noqa: E501
    m["tool_band"] = pd.cut(m["n_tools"], [-1, 3, 6, 9, 100], labels=["0-3", "4-6", "7-9", "10+"])
    rep.log("by number of tool calls (does digging more help?):")
    rep.log(m.groupby("tool_band", observed=True).agg(n=("y", "size"), agent_acc=("right", "mean"),
                                                      laundering=("y", "mean")).to_string(float_format=fmt))  # fmt: skip  # noqa: E501
    m["conf_band"] = pd.cut(m["confidence"].astype(float), [0, 0.2, 0.4, 0.6, 0.8, 1.0], include_lowest=True)
    rep.log("calibration of the stated confidence (confidence = probability of laundering it states):")
    rep.log(m.groupby("conf_band", observed=True).agg(n=("y", "size"), mean_confidence=("confidence", "mean"),
                                                      observed_laundering=("y", "mean")).to_string(float_format=fmt))  # fmt: skip  # noqa: E501
    yb, cb, pb = m["y"].to_numpy(), m["confidence"].astype(float).to_numpy(), m["probability"].to_numpy()
    rep.log(f"Brier score: agent confidence {np.mean((cb - yb) ** 2):.3f}, LightGBM probability "
            f"{np.mean((pb - yb) ** 2):.3f} (lower is better; at the 50/50 mix of these cases)")  # fmt: skip

    # -------------------------------------------------------------------------------------------- 4. complementarity
    rep.section("4. Does the agent add information beyond the LightGBM score?")
    for tag in ("v2", "v2_noscore"):
        g = runs[(runs["model"] == MAIN[0]) & (runs["mode"] == "agent") & (runs["tag"] == tag)
                 & runs["split"].isin(["test", "test2"])].drop_duplicates("alert_id")  # fmt: skip
        if len(g) < 30:
            rep.log(f"{tag}: not enough cases")
            continue
        y = g["y"].to_numpy()
        x_lgb = logit(g["probability"].to_numpy()).reshape(-1, 1)
        x_both = np.c_[x_lgb, g["confidence"].astype(float).to_numpy()]
        lr = LogisticRegression(C=1.0)
        p_lgb = cross_val_predict(lr, x_lgb, y, cv=LeaveOneOut(), method="predict_proba")[:, 1]
        p_both = cross_val_predict(lr, x_both, y, cv=LeaveOneOut(), method="predict_proba")[:, 1]
        conf = g["confidence"].astype(float).to_numpy()
        lo, hi = auc_diff_ci(y, p_lgb, p_both)
        f_lgb = LogisticRegression(C=1e6).fit(x_lgb, y)
        f_both = LogisticRegression(C=1e6).fit(x_both, y)
        lr_stat = 2 * len(y) * (log_loss(y, f_lgb.predict_proba(x_lgb)[:, 1])
                                - log_loss(y, f_both.predict_proba(x_both)[:, 1]))  # fmt: skip
        b, c, p = mcnemar((p_both >= 0.5) == y, (p_lgb >= 0.5) == y)
        rep.log(f"agent {tag} ({len(y)} cases): AUC LightGBM {roc_auc_score(y, p_lgb):.3f}, agent alone "
                f"{roc_auc_score(y, conf):.3f}, combined {roc_auc_score(y, p_both):.3f} (leave-one-out); "
                f"combined minus LightGBM {roc_auc_score(y, p_both) - roc_auc_score(y, p_lgb):+.3f} "
                f"[{lo:+.3f}; {hi:+.3f}]; accuracy at 0.5: LightGBM {((p_lgb >= 0.5) == y).mean():.3f}, combined "
                f"{((p_both >= 0.5) == y).mean():.3f} (McNemar b={b}, c={c}, p={p:.3f}); likelihood-ratio test of "
                f"adding the agent: chi2 {lr_stat:.2f}, p = {chi2.sf(lr_stat, 1):.3f}; "
                f"correlation confidence / probability {np.corrcoef(conf, g['probability'])[0, 1]:.2f}")  # fmt: skip
    rep.log("reading: if the interval of 'combined minus LightGBM' excludes 0 (or the likelihood-ratio p < 0.05), the "
            "agent brings information the score does not have. The no-score agent is the cleaner test: it never saw "
            "the score, so whatever it adds is its own")  # fmt: skip

    # -------------------------------------------------------------------------------------------- 5. self-consistency
    rep.section("5. Self-consistency: three runs of the same agent on test2 (v2, v2_rerun, v2_lg)")
    tri = runs[(runs["split"] == "test2") & (runs["model"] == MAIN[0]) & (runs["mode"] == "agent")
               & runs["tag"].isin(["v2", "v2_rerun", "v2_lg"])]  # fmt: skip
    piv = tri.pivot_table(index="alert_id", columns="tag", values=["escalate", "confidence"], aggfunc="first").dropna()
    if piv.shape[1] == 6:
        y = runs.drop_duplicates("alert_id").set_index("alert_id").loc[piv.index, "y"].to_numpy()
        esc, conf = piv["escalate"].to_numpy().astype(int), piv["confidence"].to_numpy().astype(float)
        vote, mean_conf = (esc.sum(1) >= 2).astype(int), conf.mean(1)
        unstable = esc.min(1) != esc.max(1)
        rep.log(f"{len(y)} cases; single-run accuracy {', '.join(f'{t} {(esc[:, i] == y).mean():.3f}' for i, t in enumerate(piv['escalate'].columns))}; "  # noqa: E501
                f"majority vote {(vote == y).mean():.3f}; AUC of single confidences "
                f"{', '.join(f'{roc_auc_score(y, conf[:, i]):.3f}' for i in range(3))}, of the mean confidence "
                f"{roc_auc_score(y, mean_conf):.3f}")  # fmt: skip
        rep.log(f"cases where the three runs do not all agree: {int(unstable.sum())}; their mean distance of the "
                f"confidence to 0.5: {np.abs(mean_conf[unstable] - 0.5).mean():.3f} vs {np.abs(mean_conf[~unstable] - 0.5).mean():.3f} "  # noqa: E501
                f"for stable cases; accuracy of the vote on them {(vote[unstable] == y[unstable]).mean() if unstable.any() else float('nan'):.3f}")  # fmt: skip  # noqa: E501
        rep.log("reading: instability concentrated near 0.5 means the non-determinism hits the cases the agent itself "
                "finds uncertain, the ones a human should see anyway; a vote of three costs three times as much")  # fmt: skip  # noqa: E501
    else:
        rep.log("the three runs are not all available")

    # -------------------------------------------------------------------------------------------- 6. HITL policy
    rep.section("6. Human-in-the-loop band chosen on test, evaluated on test2 (fresh sample)")
    rep.log(f"costs (relative, our assumption): wrong closure {COSTS['wrong_close']}, wrong escalation "
            f"{COSTS['wrong_escalate']}, human review {COSTS['human']} per case (the human is assumed right)")  # fmt: skip  # noqa: E501

    def band_cost(score: np.ndarray, y: np.ndarray, lo: float, hi: float) -> dict[str, float]:
        human = (score > lo) & (score < hi)
        esc = score >= hi
        auto = ~human
        wrong_close = int((auto & ~esc & (y == 1)).sum())
        wrong_esc = int((auto & esc & (y == 0)).sum())
        cost = (COSTS["wrong_close"] * wrong_close + COSTS["wrong_escalate"] * wrong_esc
                + COSTS["human"] * human.sum()) / len(y)  # fmt: skip
        return {"to_human": human.mean(), "auto_decisions": int(auto.sum()), "wrong_close": wrong_close,
                "wrong_escalate": wrong_esc, "auto_accuracy": ((esc == y)[auto]).mean() if auto.any() else np.nan,
                "cost_per_case": cost}  # fmt: skip

    grid = [(lo, hi) for lo in np.arange(0.0, 0.55, 0.05) for hi in np.arange(0.5, 1.05, 0.05) if hi > lo]
    out = []
    for router in ("agent confidence", "LightGBM probability"):
        col = "confidence" if router == "agent confidence" else "probability"
        sel = {}
        for split in ("test", "test2"):
            g = runs[(runs["split"] == split) & (runs["model"] == MAIN[0]) & (runs["mode"] == MAIN[1])
                     & (runs["tag"] == MAIN[2])].drop_duplicates("alert_id")  # fmt: skip
            sel[split] = (g[col].astype(float).to_numpy(), g["y"].to_numpy())
        if any(len(v[1]) == 0 for v in sel.values()):
            continue
        costs = [(band_cost(*sel["test"], lo, hi)["cost_per_case"], lo, hi) for lo, hi in grid]
        _, lo, hi = min(costs, key=lambda t: (t[0], -t[1], t[2]))  # cheapest; ties -> narrowest human band
        for split in ("test", "test2"):
            out.append({"router": router, "band (chosen on test)": f"{lo:.2f}-{hi:.2f}", "evaluated_on": split,
                        **band_cost(*sel[split], lo, hi)})  # fmt: skip
        for split in ("test2",):
            out.append({"router": router, "band (chosen on test)": "none: all automatic at 0.5", "evaluated_on": split,
                        **band_cost(*sel[split], 0.5, 0.5)})  # fmt: skip
            out.append({"router": router, "band (chosen on test)": "all to human", "evaluated_on": split,
                        **band_cost(*sel[split], -1, 2)})  # fmt: skip
    if out:
        rep.log(pd.DataFrame(out).to_string(index=False, float_format=fmt))
    rep.log("reading: the band is chosen on one sample and checked on the other, so the test2 line is an honest "
            "estimate; the router that gives the lower test2 cost is the better signal for sending cases to people")  # fmt: skip  # noqa: E501
    rep.log(f"run time: {time.time() - t0:,.0f} s")
    rep.save()


if __name__ == "__main__":
    main()
