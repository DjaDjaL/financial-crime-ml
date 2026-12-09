"""Project 2B, step 13 on HI-Medium: can the agent NAME the laundering pattern, and does it do better than a
classifier? (free; run once before the step-13 agent runs, to write the typology hints, and again after them).

Run from the repository root (after step 6 and some agent runs):
    uv run --extra aml --extra agent python scripts/p2b_13_typology.py
Reads:   data/interim/medium/models/p2b_06_final.joblib, aml_features_all.parquet, lgbm_eval.parquet,
         aml_all_base.parquet, alerts_valid.parquet, alerts_test.parquet, agent/runs/*.jsonl, agent/labels.parquet
Writes:  data/interim/medium/agent/typology_hints.parquet   top-3 typology guesses for every alert (for --typology-hint)
         data/interim/medium/models/p2b_13_typology.joblib  the typology classifier (explained in step 14)
         reports/p2b_13_typology_medium.txt

Why: the decision (escalate / close) is where the agent never beat LightGBM. Naming the PATTERN is a different job:
the detection model gives a probability, not a typology, and an analyst's file and a suspicious activity report
must say what the money did. The step-7 report already has a `typology` field, measured only in passing
(typology_hit_on_patterns: 14 to 33 %).

Sections:
 1. A typology classifier (the ML baseline): multiclass LightGBM on the model's own features, trained on the TRAIN
    laundering payments that belong to a documented pattern, early stopping on validation; accuracy, top-3 accuracy
    and confusion on all test laundering payments and on the alerted ones; top-3 guesses written for every alert.
 2. The agent's typology in every existing run, measured fairly: on laundering cases with a documented pattern,
    (a) exact hit over all of them (the old metric, which also counts the cases the agent closed as NONE), (b) exact
    hit among the cases it escalated, (c) "compatible" hit (a typology one leg of the true one looks like, e.g.
    FAN-IN for a GATHER-SCATTER: our definition), and the classifier on the same cases.
 3. Confusion matrices: the agent (main variants) and the classifier, on the escalated laundering cases.
 4. What the agent calls laundering that has no documented pattern.
 5. Step-13 variants (summarize_structure, typology hint) vs v2 on the same test cases: typology AND decision.
"""

from __future__ import annotations

import json
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy.stats import binomtest

from fincrime.aml import model_features as mf
from fincrime.aml.data import TARGET
from fincrime.common.config import load_yaml, repo_path
from fincrime.common.report import TextReport

PATTERNS = ["FAN-OUT", "FAN-IN", "GATHER-SCATTER", "SCATTER-GATHER", "CYCLE", "RANDOM", "BIPARTITE", "STACK"]
# A typology that one leg of the true pattern looks like (our definition): the agent sees one or two hops only.
COMPATIBLE = {"FAN-IN": {"FAN-IN", "GATHER-SCATTER"}, "FAN-OUT": {"FAN-OUT", "GATHER-SCATTER", "SCATTER-GATHER"},
              "GATHER-SCATTER": {"GATHER-SCATTER", "FAN-IN", "FAN-OUT"},
              "SCATTER-GATHER": {"SCATTER-GATHER", "FAN-OUT", "FAN-IN"}, "CYCLE": {"CYCLE"}, "RANDOM": {"RANDOM"},
              "BIPARTITE": {"BIPARTITE", "STACK"}, "STACK": {"STACK", "BIPARTITE"}}  # fmt: skip
MODEL, MODE = "claude-sonnet-5-5", "agent"


def mcnemar(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    x, z = int((a & ~b).sum()), int((~a & b).sum())
    return x, z, (binomtest(x, x + z, 0.5).pvalue if x + z else 1.0)


def features_for(path: str, feats: list[str], ids: list[int]) -> pd.DataFrame:
    return ds.dataset(path, format="parquet", partitioning="hive").to_table(
        columns=["tx_id", *feats], filter=ds.field("tx_id").isin(ids)).to_pandas()  # fmt: skip


def load_runs(agent_dir) -> pd.DataFrame:
    rows = []
    for path in sorted((agent_dir / "runs").glob("*.jsonl")):
        split, model, mode, *tag = path.stem.split("_")
        if model == "dry-run":
            continue
        for line in path.open(encoding="utf-8"):
            r = json.loads(line)
            rp = r.get("report") or {}
            if r["status"] != "ok" or not rp:
                continue
            tools = [c["tool"] for c in r.get("tool_calls") or []]
            rows.append({"split": split, "model": model, "mode": mode, "tag": "_".join(tag) or "v1",
                         "alert_id": r["alert_id"], "escalate": int(rp["recommendation"] == "escalate"),
                         "typology": rp.get("typology"), "struct_calls": tools.count("summarize_structure")})
    df = pd.DataFrame(rows)
    return df.drop_duplicates(["split", "model", "mode", "tag", "alert_id"], keep="last")


def agent_sections(rep: TextReport, runs: pd.DataFrame, labels: pd.DataFrame, hints: pd.DataFrame,
                   ev_alerted: pd.DataFrame) -> None:  # fmt: skip
    """Sections 2 to 5 (in memory, testable)."""
    fmt = lambda v: f"{v:.3f}"  # noqa: E731
    # -------------------------------------------------------------------------------------------- 2. agent
    rep.section("2. The agent's typology in every run, on laundering cases with a documented pattern")
    if runs.empty:
        rep.log("no runs found")
        return
    runs = runs.merge(labels, on="alert_id").merge(hints[["alert_id", "ml_top1"]], on="alert_id", how="left")
    pat = runs[(runs["eval_is_laundering"] == 1) & runs["eval_pattern_type"].isin(PATTERNS)].copy()
    pat["hit"] = pat["typology"] == pat["eval_pattern_type"]
    pat["compatible"] = [p in COMPATIBLE[t] for t, p in zip(pat["eval_pattern_type"], pat["typology"], strict=True)]
    pat["ml_hit"] = pat["ml_top1"] == pat["eval_pattern_type"]
    out = []
    for (split, model, mode, tag), g in pat.groupby(["split", "model", "mode", "tag"]):
        e = g[g["escalate"] == 1]
        out.append({"split": split, "model": model.replace("claude-", ""), "mode": mode, "tag": tag, "n": len(g),
                    "escalated": len(e), "hit_all": g["hit"].mean(), "hit_escalated": e["hit"].mean(),
                    "compatible_escalated": e["compatible"].mean(), "classifier_same_escalated": e["ml_hit"].mean(),
                    "classifier_all": g["ml_hit"].mean()})  # fmt: skip
    rep.log(pd.DataFrame(out).to_string(index=False, float_format=fmt))
    rep.log("hit_all = the old metric (closed cases count as misses); hit_escalated = typology named right among the "
            "laundering cases the agent escalated; classifier_* = the ML baseline on the same cases (chance ~ 1/8)")  # fmt: skip  # noqa: E501

    # -------------------------------------------------------------------------------------------- 3. confusion
    rep.section("3. Confusion on escalated laundering cases (rows = truth, columns = named)")
    main = pat[(pat["model"] == MODEL) & (pat["mode"] == MODE) & pat["split"].isin(["test", "test2", "l2d"])]
    for tag in ("v2", "v2_card_past", "v2_struct", "v2_hint", "v2_card_past_struct_hint"):
        g = main[(main["tag"] == tag) & (main["escalate"] == 1)]
        if len(g) >= 10:
            rep.log(f"agent {tag} ({len(g)} cases, test + test2 + l2d):")
            rep.log(pd.crosstab(g["eval_pattern_type"], g["typology"]).to_string())
    g = ev_alerted
    rep.log(f"classifier on all alerted test laundering ({len(g):,}):")
    rep.log(pd.crosstab(g["pattern_type"], g["ml_top1"]).to_string())

    # -------------------------------------------------------------------------------------------- 4. no pattern
    rep.section("4. Laundering without a documented pattern: what does the agent call it?")
    nop = runs[(runs["eval_is_laundering"] == 1) & runs["eval_pattern_type"].isna() & (runs["model"] == MODEL)
               & (runs["mode"] == MODE)]  # fmt: skip
    if len(nop):
        rep.log(pd.crosstab(nop["tag"], nop["typology"]).to_string())
        rep.log("(AMLworld: laundering outside the 8 patterns; OTHER or NONE are the honest answers)")

    # -------------------------------------------------------------------------------------------- 5. variants
    rep.section("5. Step-13 variants vs v2 on the same test cases (test + test2): typology and decision")
    tst = runs[(runs["model"] == MODEL) & (runs["mode"] == MODE) & runs["split"].isin(["test", "test2"])].copy()
    tst["right"] = tst["escalate"] == tst["eval_is_laundering"]
    tags = [t for t in ("v2", "v2_card_past", "v2_struct", "v2_hint", "v2_card_past_struct", "v2_card_past_struct_hint")
            if (tst["tag"] == t).any()]  # fmt: skip
    piv = tst[tst["tag"].isin(tags)].pivot_table(index="alert_id", columns="tag", values="right", aggfunc="first")
    common = piv.dropna().index
    out = []
    ref = tst[(tst["tag"] == "v2") & tst["alert_id"].isin(common)].set_index("alert_id").loc[common]
    for t in tags:
        g = tst[(tst["tag"] == t) & tst["alert_id"].isin(common)].set_index("alert_id").loc[common]
        p = g[(g["eval_is_laundering"] == 1) & g["eval_pattern_type"].isin(PATTERNS)]
        pe = p[p["escalate"] == 1]
        b, c, pv = mcnemar(g["right"].to_numpy(), ref["right"].to_numpy())
        out.append({"variant": t, "cases": len(g), "decision_accuracy": g["right"].mean(), "mcnemar_p_vs_v2": pv,
                    "typology_hit_all": (p["typology"] == p["eval_pattern_type"]).mean(),
                    "typology_hit_escalated": (pe["typology"] == pe["eval_pattern_type"]).mean(),
                    "classifier_same_escalated": (pe["ml_top1"] == pe["eval_pattern_type"]).mean(),
                    "share_calling_structure": (g["struct_calls"] > 0).mean()})  # fmt: skip
    if out:
        rep.log(f"{len(common)} cases with a report in every variant")
        rep.log(pd.DataFrame(out).to_string(index=False, float_format=fmt))


def main() -> None:
    rep = TextReport("p2b_13_typology_medium")
    t0 = time.time()
    interim = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"])
    cfg, mcfg = load_yaml("configs/agent.yaml"), load_yaml("configs/model_aml.yaml")
    agent_dir = interim / "agent"
    fmt = lambda v: f"{v:.3f}"  # noqa: E731
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    # -------------------------------------------------------------------------------------------- 1. classifier
    rep.section("1. A typology classifier (ML baseline): which pattern, IF laundering?")
    bundle = joblib.load(interim / "models" / "p2b_06_final.joblib")
    feats, cats = bundle["features"], bundle["categories"]
    fa = ds.dataset(str(interim / "aml_features_all.parquet"), format="parquet", partitioning="hive")
    data = {}
    for blk in ("train", "valid"):
        flt = (ds.field("block") == blk) & (ds.field(TARGET) == 1) & ds.field("pattern_type").is_valid()
        data[blk] = fa.to_table(columns=[*feats, "pattern_type"], filter=flt).to_pandas()
        data[blk] = data[blk][data[blk]["pattern_type"].isin(PATTERNS)]
        rep.log(f"{blk}: {len(data[blk]):,} laundering payments with a documented pattern; "
                + ", ".join(f"{k} {v}" for k, v in data[blk]["pattern_type"].value_counts().items()))  # fmt: skip
    params = {k: v for k, v in mcfg["lightgbm"].items() if k not in ("objective", "early_stopping_rounds")}
    clf = lgb.LGBMClassifier(**{**params, "objective": "multiclass", "random_state": 42})
    clf.fit(mf.to_lgbm_frame(data["train"], feats, cats), data["train"]["pattern_type"],
            eval_set=[(mf.to_lgbm_frame(data["valid"], feats, cats), data["valid"]["pattern_type"])],
            eval_metric="multi_logloss",
            callbacks=[lgb.early_stopping(mcfg["lightgbm"]["early_stopping_rounds"], verbose=False)])  # fmt: skip
    classes = list(clf.classes_)
    rep.log(f"multiclass LightGBM: {clf.best_iteration_} trees (early stopping on validation), classes {classes}")
    joblib.dump({"model": clf, "classes": classes, "features": feats, "categories": cats},
                interim / "models" / "p2b_13_typology.joblib")  # step 14 explains this classifier's guesses

    base = ds.dataset(str(interim / "aml_all_base.parquet"), format="parquet")
    test_pos = base.to_table(columns=["tx_id", "pattern_type"],
                             filter=(ds.field("block") == "test") & (ds.field(TARGET) == 1)).to_pandas()  # fmt: skip
    test_pos = test_pos[test_pos["pattern_type"].isin(PATTERNS)]
    alerts = []
    for f, prefix in (("alerts_valid.parquet", "V-"), ("alerts_test.parquet", "T-")):
        a = pd.read_parquet(interim / f, columns=["tx_id"])
        alerts.append(a.assign(alert_id=prefix + a["tx_id"].astype(str)))
    alerts = pd.concat(alerts, ignore_index=True)
    ids = sorted(set(test_pos["tx_id"].astype(int)) | set(alerts["tx_id"].astype(int)))
    x = features_for(str(interim / "lgbm_eval.parquet"), feats, ids)
    proba = clf.predict_proba(mf.to_lgbm_frame(x, feats, cats))
    pred = pd.DataFrame(proba, columns=classes).assign(tx_id=x["tx_id"].to_numpy())
    pred["ml_top1"] = np.array(classes)[proba.argmax(axis=1)]
    top3 = np.argsort(-proba, axis=1)[:, :3]
    pred["ml_top3"] = [[classes[j] for j in row] for row in top3]
    ev = test_pos.merge(pred, on="tx_id")
    alerted = ev["tx_id"].isin(alerts["tx_id"])
    for name, g in (("all test laundering payments with a pattern", ev), ("those the detector alerted on", ev[alerted])):  # noqa: E501
        hit1 = (g["ml_top1"] == g["pattern_type"]).mean()
        hit3 = np.mean([t in s for t, s in zip(g["pattern_type"], g["ml_top3"], strict=True)])
        comp = np.mean([p in COMPATIBLE[t] for t, p in zip(g["pattern_type"], g["ml_top1"], strict=True)])
        rep.log(f"{name}: {len(g):,}; top-1 {hit1:.3f}, top-3 {hit3:.3f}, compatible {comp:.3f}")
    rep.log("per true typology (alerted test laundering): share named right by the classifier")
    g = ev[alerted]
    rep.log(g.assign(hit=g["ml_top1"] == g["pattern_type"]).groupby("pattern_type")["hit"].agg(["size", "mean"])
            .to_string(float_format=fmt))  # fmt: skip
    k = cfg["typology"]["top_k"]
    hints = alerts.merge(pred, on="tx_id")
    hints["hint"] = [json.dumps([{"typology": classes[j], "probability": round(float(r[j]), 2)}
                                 for j in np.argsort(-r)[:k]]) for r in hints[classes].to_numpy()]  # fmt: skip
    hints[["alert_id", "hint", "ml_top1"]].to_parquet(agent_dir / cfg["typology"]["hints_file"], index=False)
    rep.log(f"hints written for {len(hints):,} alerts (valid + test) -> {cfg['typology']['hints_file']}; caution: "
            "validation alerts were used for early stopping, so their hints are slightly optimistic")  # fmt: skip

    agent_sections(rep, load_runs(agent_dir), pd.read_parquet(agent_dir / "labels.parquet"), hints, ev[alerted])
    rep.log(f"run time: {time.time() - t0:,.0f} s")
    rep.save()


if __name__ == "__main__":
    main()
