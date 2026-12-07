"""Project 2B, step 7 v2: compare every agent configuration on the TEST cases, with decision thresholds chosen on DEV.

Run from the repository root after the runs of p2b_07b (no API call, no cost):
    uv run --extra aml --extra agent python scripts/p2b_07c_compare.py
Reads:   data/interim/medium/agent/runs/*.jsonl (file name = <split>_<model>_<mode>[_<tag>].jsonl; no tag = v1),
         labels.parquet, alerts_valid.parquet, alerts_test.parquet
Writes:  data/interim/medium/agent/compare.csv, reports/p2b_07c_compare_medium.txt

Why a separate comparison
- The agent's own verdict is one decision rule. Its stated confidence gives another: "escalate if confidence >= t".
  The threshold t must be chosen on the DEV cases (validation alerts), never on the test cases, then applied once to
  the test cases. Same treatment for LightGBM ("escalate if probability >= t", t chosen on the same dev cases), so
  the comparison is fair.
- Paired test (McNemar, exact): every configuration and LightGBM decide on the SAME 60 cases. What matters is the
  cases where they disagree: if one is right on b of them and the other on c, under "equally good" b follows a
  Binomial(b + c, 1/2). With 60 cases, only large differences can be detected; the p-value says how large.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from fincrime.agent.evaluate import cost_usd, decision_metrics
from fincrime.common.config import load_yaml, repo_path
from fincrime.common.report import TextReport

REAL_SHARE = 0.591


def parse_name(stem: str) -> tuple[str, str, str, str]:
    """'test_claude-sonnet-5-5_agent_v2_noscore' -> ('test', 'claude-sonnet-5-5', 'agent', 'v2_noscore')."""
    split, model, mode, *tag = stem.split("_")
    return split, model, mode, "_".join(tag) or "v1"


def best_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """Threshold maximising accuracy of 'score >= t'; ties broken towards 0.5 (the natural cut)."""
    cands = np.unique(np.r_[score, 0.5, 1.01])
    acc = np.array([((score >= t).astype(int) == y).mean() for t in cands])
    best = cands[acc == acc.max()]
    return float(best[np.argmin(np.abs(best - 0.5))])


def mcnemar(right_a: np.ndarray, right_b: np.ndarray) -> tuple[int, int, float]:
    b, c = int((right_a & ~right_b).sum()), int((~right_a & right_b).sum())
    return b, c, (binomtest(b, b + c, 0.5).pvalue if b + c else 1.0)


def main() -> None:
    rep = TextReport("p2b_07c_compare_medium")
    t0 = time.time()
    cfg = load_yaml("configs/agent.yaml")
    prices = cfg["budget"]["prices_usd_per_mtok"]
    interim = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"])
    agent_dir = interim / "agent"
    labels = pd.read_parquet(agent_dir / "labels.parquet")[["alert_id", "eval_is_laundering"]]
    probs = []
    for f, prefix in (("alerts_valid.parquet", "V-"), ("alerts_test.parquet", "T-")):
        a = pd.read_parquet(interim / f, columns=["tx_id", "probability"])
        probs.append(pd.DataFrame({"alert_id": prefix + a["tx_id"].astype(str), "probability": a["probability"]}))
    prob = pd.concat(probs, ignore_index=True)

    # ------------------------------------------------------------------------------------------- 1. all runs
    rep.section("1. Runs found")
    rows = []
    for path in sorted((agent_dir / "runs").glob("*.jsonl")):
        split, model, mode, tag = parse_name(path.stem)
        if model == "dry-run":
            continue
        n = 0
        for line in path.open(encoding="utf-8"):
            r = json.loads(line)
            rp = r.get("report") or {}
            rows.append({"split": split, "model": model, "mode": mode, "tag": tag, "alert_id": r["alert_id"],
                         "ok": r["status"] == "ok", "escalate": rp.get("recommendation") == "escalate",
                         "confidence": rp.get("confidence", np.nan),
                         "cost": cost_usd(r.get("usage", {}),
                                          prices.get(model, {"input": 0, "output": 0}))})  # fmt: skip
            n += 1
        rep.log(f"{path.name}: {n} runs")
    runs = pd.DataFrame(rows).merge(labels, on="alert_id").merge(prob, on="alert_id")
    # a configuration re-run on the same split replaces the older runs (files are read in name order)
    runs = runs.drop_duplicates(["split", "model", "mode", "tag", "alert_id"], keep="last")
    y_of = runs.drop_duplicates("alert_id").set_index("alert_id")

    # ------------------------------------------------------------------------------------------- 2 + 3. per split
    dev_ids = sorted(runs.loc[runs["split"] == "dev", "alert_id"].unique())
    y_dev = y_of.loc[dev_ids, "eval_is_laundering"].to_numpy()
    t_lgb = best_threshold(y_dev, y_of.loc[dev_ids, "probability"].to_numpy()) if dev_ids else 0.5
    rep.log(f"{len(dev_ids)} dev cases; LightGBM threshold chosen on dev: {t_lgb:.3f}")
    out = []
    for split in [s for s in ("test", "test2") if (runs["split"] == s).any()]:
        rep.section(f"Evaluation split {split} (thresholds chosen on dev)")
        test_ids = sorted(runs.loc[runs["split"] == split, "alert_id"].unique())
        yt = y_of.loc[test_ids, "eval_is_laundering"].to_numpy()
        pt = y_of.loc[test_ids, "probability"].to_numpy()
        ref = {"0.5": (pt >= 0.5).astype(int), f"{t_lgb:.3f} (dev)": (pt >= t_lgb).astype(int)}
        for name, pred in ref.items():
            m = decision_metrics(yt, pred, pt, REAL_SHARE)
            out.append({"split": split, "config": "LightGBM", "rule": f"probability >= {name}", **m})
        lgb_right = ref["0.5"] == yt
        for (model, mode, tag), g in runs.groupby(["model", "mode", "tag"]):
            te = g[(g["split"] == split) & g["ok"]].set_index("alert_id").reindex(test_ids)
            if not (g["split"] == split).any():
                continue
            if te["ok"].isna().any():
                rep.log(f"{model} / {mode} / {tag}: incomplete on {split} ({int(te['ok'].notna().sum())} valid), "
                        "skipped")  # fmt: skip
                continue
            dv = g[(g["split"] == "dev") & g["ok"]]
            conf = te["confidence"].astype(float).to_numpy()
            base = {"cost_per_case": g["cost"].mean(), "corr_conf_prob": float(np.corrcoef(conf, pt)[0, 1])}
            rules = {"verdict": te["escalate"].astype(int).to_numpy()}
            if len(dv):
                t = best_threshold(dv["eval_is_laundering"].to_numpy(), dv["confidence"].astype(float).to_numpy())
                rules[f"confidence >= {t:.2f} (dev)"] = (conf >= t).astype(int)
            for rule, pred in rules.items():
                m = decision_metrics(yt, pred, conf, REAL_SHARE)
                b, c, p = mcnemar(pred == yt, lgb_right)
                out.append({"split": split, "config": f"{model.replace('claude-', '')}, {mode}, {tag}", "rule": rule,
                            **base, **m, "right_only_agent": b, "right_only_lgbm": c, "mcnemar_p": p})  # fmt: skip
    res = pd.DataFrame(out)
    res.to_csv(agent_dir / "compare.csv", index=False)
    pd.set_option("display.width", 280)
    rep.section("Summary")
    cols = ["split", "config", "rule", "accuracy", "acc_ci_low", "acc_ci_high", "precision", "recall",
            "precision_at_real_mix", "auc_confidence", "right_only_agent", "right_only_lgbm", "mcnemar_p",
            "corr_conf_prob", "cost_per_case"]
    rep.log(res[[c for c in cols if c in res]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    rep.log("right_only_agent / right_only_lgbm: cases where only one of the two is right (vs LightGBM >= 0.5); "
            "mcnemar_p: exact paired test of equal accuracy")  # fmt: skip
    rep.log(f"run time: {time.time() - t0:,.0f} s")
    rep.save()


if __name__ == "__main__":
    main()
