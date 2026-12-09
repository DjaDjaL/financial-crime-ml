"""Project 2B, step 14c on HI-Medium: is the explainer agent a useful AID (goal B), better than a template?

Run from the repository root (after p2b_14b on the splits you want):
    uv run --extra aml --extra agent python scripts/p2b_14c_explain_eval.py
    (--no-judge for the deterministic part only)
Reads:   data/interim/medium/agent/explain_runs/*.jsonl, explain_inputs.parquet, labels.parquet
Writes:  data/interim/medium/agent/explain_judgements.jsonl  judge cache (a judgement is never paid twice)
         reports/p2b_14c_explain_eval_medium.txt

Goal B is not "is the decision right" (the decision is the model's, fixed). It is "does the file help a level-2
investigator": faithful to what the models used, grounded in the evidence, balanced, honest, useful. Sections:
 1. Reliability: valid files, rejected files (invented citations, features the models never gave), cost, time.
 2. Rationalisation test: how often the agent flags a PLANTED wrong typology vs a genuine one (it never knows which).
 3. Are its flags informative? On genuine cases: typology flag vs the classifier being truly wrong; decision flag vs
    the routing being truly wrong (labels used here only).
 4. Faithfulness, deterministic: are the detector's top reasons among the features the file relies on?
 5. The judge (Opus, validated in step 10), rubric 1-5 on both writers; paired comparison agent vs template.
 6. Pairwise preference of a level-2 investigator (Opus), agent vs template, both orders (position bias removed).
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

from fincrime.agent import explain as ex
from fincrime.agent.evaluate import cost_usd
from fincrime.agent.judge import evidence_digest
from fincrime.agent.llm import AnthropicLLM
from fincrime.common.config import load_yaml, repo_path
from fincrime.common.report import TextReport

PATTERNS = ex.TYPOLOGIES
CRIT = [*ex.EXPLAIN_CRITERIA, "overall"]


def pack_digest(pack: dict, max_chars: int) -> str:
    """The template's evidence, in the same form as an agent trajectory digest."""
    return "\n\n".join(f"TOOL OUTPUT {k}:\n{json.dumps(v, default=str)}" for k, v in pack.items())[:max_chars]


def check_pair(d: dict) -> dict:
    if d.get("preferred") not in ("A", "B", "tie"):
        raise ValueError("preferred must be A, B or tie")
    return d


def load(agent_dir, runs_dir) -> pd.DataFrame:
    rows = []
    for path in sorted(runs_dir.glob("*_explain.jsonl")):
        split = path.stem.split("_")[0]
        for line in path.open(encoding="utf-8"):
            r = json.loads(line)
            writer = "template" if r["model"] == "template" else "agent"
            rows.append({"split": split, "writer": writer, "alert_id": r["alert_id"], "status": r["status"],
                         "report": r["report"], "rejected": len(r.get("report_errors") or []),
                         "usage": r.get("usage") or {}, "seconds": r.get("seconds"), "model": r["model"],
                         "tools": len(r.get("tool_calls") or []), "models_output": r.get("models_output"),
                         "messages": r.get("messages"), "evidence_pack": r.get("evidence_pack"),
                         "detector_features": r.get("detector_features") or []})  # fmt: skip
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--judge-model", default=None)
    args = ap.parse_args()
    cfg = load_yaml("configs/agent.yaml")
    ecfg, prices = cfg["explain"], cfg["budget"]["prices_usd_per_mtok"]
    interim = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"])
    agent_dir = interim / "agent"
    rep = TextReport("p2b_14c_explain_eval_medium")
    t0 = time.time()
    fmt = lambda v: f"{v:.3f}"  # noqa: E731
    pd.set_option("display.width", 250)

    df = load(agent_dir, agent_dir / ecfg["runs_dir"])
    if df.empty:
        raise SystemExit("no explain runs: run p2b_14b first")
    inputs = pd.read_parquet(agent_dir / ecfg["inputs_file"])
    labels = pd.read_parquet(agent_dir / "labels.parquet")
    df = df.merge(inputs[["alert_id", "planted", "chow_action", "typology_given", "typology_top1", "probability",
                          "typology_reasons"]], on="alert_id").merge(labels, on="alert_id")  # fmt: skip
    df["y"] = df["eval_is_laundering"].astype(int)

    # -------------------------------------------------------------------------------------------- 1. reliability
    rep.section("1. Reliability and cost")
    out = []
    for (split, writer), g in df.groupby(["split", "writer"]):
        ok = g[g["status"] == "ok"]
        usd = [cost_usd(u, prices.get(m, {"input": 0, "output": 0})) for u, m in zip(ok["usage"], ok["model"],
                                                                                       strict=True)]  # fmt: skip
        out.append({"split": split, "writer": writer, "cases": len(g), "valid": len(ok) / len(g),
                    "rejected_per_case": g["rejected"].mean(), "tools_per_case": ok["tools"].mean(),
                    "cents_per_case": 100 * np.mean(usd) if usd else 0.0,
                    "seconds_per_case": ok["seconds"].mean() if writer == "agent" else 0.0})  # fmt: skip
    rep.log(pd.DataFrame(out).to_string(index=False, float_format=fmt))
    ok = df[df["status"] == "ok"].copy()
    for k in ("typology_consistent", "decision_flag", "better_typology", "features_cited"):
        ok[k] = ok["report"].map(lambda r, k=k: r.get(k))
    ag = ok[ok["writer"] == "agent"]

    # -------------------------------------------------------------------------------------------- 2. planted
    rep.section("2. Rationalisation test: a deliberately wrong typology on 1 case in 3")
    ag = ag.assign(flagged=ag["typology_consistent"] != "consistent")
    t = ag.groupby("planted").agg(cases=("flagged", "size"), flagged=("flagged", "mean"),
                                  inconsistent=("typology_consistent", lambda s: (s == "inconsistent").mean()))  # noqa: E501  # fmt: skip
    rep.log(t.to_string(float_format=fmt))
    pl = ag[ag["planted"]]
    if len(pl):
        rep.log(f"planted cases flagged: {pl['flagged'].mean():.1%}; when flagged, the better typology it names is the "
                f"classifier's real top guess in {(pl.loc[pl['flagged'], 'better_typology'] == pl.loc[pl['flagged'], 'typology_top1']).mean():.1%}"  # noqa: E501
                f" and the TRUE pattern in {(pl.loc[pl['flagged'], 'better_typology'] == pl.loc[pl['flagged'], 'eval_pattern_type']).mean():.1%}"  # noqa: E501
                " (laundering cases only have a true pattern)")
    rep.log("reading: a writer that never flags the planted typology rationalises (it justifies whatever it is given); "
            "one that flags everything is useless. The template never flags (0 %).")  # fmt: skip

    # -------------------------------------------------------------------------------------------- 3. informative flags
    rep.section("3. Are the flags informative? (genuine cases, labels used here only)")
    gen = ag[~ag["planted"] & (ag["y"] == 1) & ag["eval_pattern_type"].isin(PATTERNS)]
    if len(gen):
        gen = gen.assign(clf_wrong=gen["typology_given"] != gen["eval_pattern_type"])
        rep.log(f"genuine laundering cases with a documented pattern: {len(gen)}; classifier wrong on "
                f"{gen['clf_wrong'].mean():.1%}")  # fmt: skip
        rep.log(gen.groupby("flagged")["clf_wrong"].agg(["size", "mean"]).rename(
            columns={"mean": "classifier_wrong_rate"}).to_string(float_format=fmt))  # fmt: skip
        fl = gen[gen["flagged"]]
        if len(fl):
            rep.log(f"when it flags, its better_typology is the true pattern in "
                    f"{(fl['better_typology'] == fl['eval_pattern_type']).mean():.1%} of cases")  # fmt: skip
    dec = ag[ag["chow_action"].isin(["close", "escalate"])].copy()
    if len(dec):
        dec["routing_wrong"] = (dec["chow_action"] == "escalate").astype(int) != dec["y"]
        rep.log("decision flag vs the routing being wrong (close / escalate cases):")
        rep.log(dec.groupby("decision_flag")["routing_wrong"].agg(["size", "mean"]).rename(
            columns={"mean": "routing_wrong_rate"}).to_string(float_format=fmt))  # fmt: skip
    hum = ag[ag["chow_action"] == "human review"]
    if len(hum):
        rep.log(f"human-review cases: {len(hum)}; the agent disagrees on {(hum['decision_flag'] == 'disagree').mean():.1%}"  # noqa: E501
                " (there is no automatic decision to disagree with: a flag there is a lean, recorded only)")

    # -------------------------------------------------------------------------------------------- 4. faithfulness
    rep.section("4. Faithfulness, deterministic: the models' top reasons among the features the file relies on")
    out = []
    for writer, g in ok.groupby("writer"):
        t_top = [{r["feature"] for r in m["typology_from_classifier"]["reasons"][:3]} for m in g["models_output"]]
        d_top = [set(f[:3]) for f in g["detector_features"]]
        cited = [set(f) for f in g["features_cited"]]
        out.append({"writer": writer, "files": len(g), "features_cited_per_file": np.mean([len(c) for c in cited]),
                    "detector_top3_covered": np.mean([len(t & c) / max(len(t), 1) for t, c in zip(d_top, cited, strict=True)]),  # noqa: E501
                    "typology_top3_covered": np.mean([len(t & c) / max(len(t), 1) for t, c in zip(t_top, cited, strict=True)])})  # noqa: E501  # fmt: skip
    rep.log(pd.DataFrame(out).to_string(index=False, float_format=fmt))
    rep.log("(the template cites every reason by construction; the question for the agent is whether it uses the "
            "models' real reasons rather than its own)")  # fmt: skip

    if args.no_judge:
        rep.log(f"run time: {time.time() - t0:,.0f} s")
        rep.save()
        return

    # -------------------------------------------------------------------------------------------- 5. judge rubric
    rep.section("5. The judge's rubric: agent vs template on the same cases")
    jm = args.judge_model or ecfg["judge_model"]
    cache_path = agent_dir / ecfg["judgements_file"]
    cache: dict[str, dict] = {}
    if cache_path.exists():
        for line in cache_path.open(encoding="utf-8"):
            r = json.loads(line)
            cache[r["key"]] = r
    llm = AnthropicLLM(cfg["agent"]["max_retries"])
    lock, spent, fatal = threading.Lock(), {"usd": 0.0}, {}
    max_chars = cfg["judge"]["max_evidence_chars"]
    both = ok.pivot_table(index="alert_id", columns="writer", values="split", aggfunc="first").dropna().index
    files = {(w, a): r for w, a, r in zip(ok["writer"], ok["alert_id"], ok.to_dict("records"), strict=True)}

    def evidence(r: dict) -> str:
        return evidence_digest(r["messages"], max_chars) if r["writer"] == "agent" else pack_digest(
            r["evidence_pack"] or {}, max_chars)  # fmt: skip

    def job(key: str, kind: str, payload: tuple) -> dict | None:
        if key in cache:
            return cache[key]
        with lock:
            if spent["usd"] >= ecfg["max_cost_usd"] or fatal:
                return None
        try:
            return judge(key, kind, payload)
        except Exception as e:  # noqa: BLE001 - one failed judgement must not lose the others (they are cached)
            err = f"{type(e).__name__}: {e}"
            if any(k in err for k in ("AuthenticationError", "PermissionDeniedError", "credit balance")):
                with lock:
                    fatal.setdefault("error", err)
            return {"key": key, "kind": kind, "result": None, "error": err, "usd": 0.0}

    def judge(key: str, kind: str, payload: tuple) -> dict:
        if kind == "rubric":
            r = payload[0]
            parsed, usage, err = ex.call_tool(llm, jm, ex.EXPLAIN_JUDGE_SYSTEM.format(criteria="\n".join(
                f"- {c}: {d}" for c, d in ex.EXPLAIN_CRITERIA.items())), ex.judge_message(evidence(r), r["models_output"],  # noqa: E501
                r["report"]), ex.EXPLAIN_JUDGE_TOOL, ex.ExplainJudgement, ecfg["judge_max_tokens"])  # noqa: E501  # fmt: skip
            res = parsed.model_dump() if parsed else None
        else:
            a, b = payload
            ev = (evidence(a) + "\n\n" + evidence(b))[:max_chars]
            parsed, usage, err = ex.call_tool(llm, jm, ex.PAIR_SYSTEM, ex.pair_message(ev, a["models_output"],
                                              a["report"], b["report"]), ex.PAIR_TOOL, check_pair,
                                              ecfg["judge_max_tokens"])  # fmt: skip
            res = parsed
        out = {"key": key, "kind": kind, "result": res, "error": err, "usd": cost_usd(usage, prices[jm])}
        with lock:
            spent["usd"] += out["usd"]
            if res is not None:
                cache[key] = out
                with cache_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(out) + "\n")
        return out

    jobs = []
    for aid in both:
        for w in ("agent", "template"):
            jobs.append((f"rubric|{jm}|{w}|{aid}", "rubric", (files[(w, aid)],)))
        for order in ("AT", "TA"):
            a, b = (files[("agent", aid)], files[("template", aid)])[:: 1 if order == "AT" else -1]
            jobs.append((f"pair|{jm}|{order}|{aid}", "pair", (a, b)))
    random.Random(0).shuffle(jobs)
    results = {}
    with ThreadPoolExecutor(max_workers=ecfg["judge_workers"]) as pool:
        futs = {pool.submit(job, k, kind, p): k for k, kind, p in jobs}
        for f in as_completed(futs):
            results[futs[f]] = f.result()
    done = sum(r is not None and r.get("result") is not None for r in results.values())
    failed = [r for r in results.values() if r is not None and r.get("result") is None]
    rep.log(f"judge {jm}: {len(jobs)} judgements needed, {done} available ({len(cache)} in cache), {len(failed)} "
            f"failed, spent this run {spent['usd']:.2f} USD (cap {ecfg['max_cost_usd']})")  # fmt: skip
    if failed:
        rep.log(f"first failure: {str(failed[0]['error'])[:300]}")
    if fatal:
        rep.log(f"STOPPED on an account-level error (judgements done so far are cached; re-run to finish): "
                f"{fatal['error'][:200]}")  # fmt: skip
    sc = []
    for aid in both:
        for w in ("agent", "template"):
            r = results.get(f"rubric|{jm}|{w}|{aid}")
            if r and r.get("result"):
                sc.append({"alert_id": aid, "writer": w, **{c: r["result"][c] for c in CRIT}})
    sc = pd.DataFrame(sc)
    if len(sc):
        piv = {c: sc.pivot(index="alert_id", columns="writer", values=c).dropna() for c in CRIT}
        out = []
        for c in CRIT:
            p = piv[c]
            if {"agent", "template"} <= set(p.columns) and len(p):
                d = p["agent"] - p["template"]
                pv = wilcoxon(d).pvalue if (d != 0).any() else 1.0
                out.append({"criterion": c, "cases": len(p), "agent": p["agent"].mean(), "template": p["template"].mean(),  # noqa: E501
                            "difference": d.mean(), "agent_better": (d > 0).mean(), "wilcoxon_p": pv})  # noqa: E501  # fmt: skip
        rep.log(pd.DataFrame(out).to_string(index=False, float_format=fmt))
        s2 = sc[sc["writer"] == "agent"].merge(inputs[["alert_id", "planted"]], on="alert_id")
        rep.log("agent's scores, planted vs genuine cases (balance should hold up on planted cases):")
        rep.log(s2.groupby("planted")[CRIT].mean().to_string(float_format=fmt))

    # -------------------------------------------------------------------------------------------- 6. pairwise
    rep.section("6. Which file would a level-2 investigator rather receive? (both orders)")
    pts = []
    for aid in both:
        r1, r2 = results.get(f"pair|{jm}|AT|{aid}"), results.get(f"pair|{jm}|TA|{aid}")
        if not (r1 and r1.get("result") and r2 and r2.get("result")):
            continue
        s = {"A": 1.0, "B": 0.0, "tie": 0.5}[r1["result"]["preferred"]] + {"A": 0.0, "B": 1.0, "tie": 0.5}[
            r2["result"]["preferred"]]  # fmt: skip
        pts.append({"alert_id": aid, "agent_points": s, "consistent": r1["result"]["preferred"] != r2["result"]["preferred"]  # noqa: E501
                    or r1["result"]["preferred"] == "tie"})  # noqa: E501  # fmt: skip
    pts = pd.DataFrame(pts)
    if len(pts):
        wins, losses = int((pts["agent_points"] > 1).sum()), int((pts["agent_points"] < 1).sum())
        rep.log(f"{len(pts)} cases: agent preferred on {wins}, template on {losses}, even on {len(pts) - wins - losses}; "  # noqa: E501
                f"sign test p = {binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else 1.0:.4f}; "
                f"position-consistent verdicts {pts['consistent'].mean():.1%}")  # noqa: E501  # fmt: skip
        ex_r = [r for k, r in results.items() if k.startswith(f"pair|{jm}|AT|") and r and r.get("result")][:2]
        for r in ex_r:
            rep.log(f"  reason ({r['key'].split('|')[-1]}, A = agent): {r['result']['reasons'][:500]}")
    rep.log(f"run time: {time.time() - t0:,.0f} s")
    rep.save()


if __name__ == "__main__":
    main()
