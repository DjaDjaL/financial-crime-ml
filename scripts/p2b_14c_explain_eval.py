"""Project 2B, step 14c on HI-Medium: is the explainer agent a useful AID (goal B), better than a template, and
better than a single call?

Run from the repository root (after p2b_14b on the splits and variants you want):
    uv run --extra aml --extra agent python scripts/p2b_14c_explain_eval.py
    (--no-judge for the deterministic part only; --rubric / --pairs to choose what the judge does)
Reads:   data/interim/medium/agent/explain_runs/*.jsonl, explain_inputs.parquet, labels.parquet
Writes:  data/interim/medium/agent/explain_judgements.jsonl  judge cache (a judgement is never paid twice)
         reports/p2b_14c_explain_eval_medium.txt

Writers (from the file names of p2b_14b): template (no LLM), agent (first round, label flag), agent_prob (agent,
probability flag), single_prob (one call, fixed evidence pack, probability flag).

Goal B is not "is the decision right" (the decision is the model's, fixed). It is "does the file help a level-2
investigator": faithful to what the models used, grounded in the evidence, balanced, honest, useful. Sections:
 1. Reliability: valid files, rejected files (invented citations, features the models never gave), cost, time.
 2. Rationalisation test: how often each writer flags a PLANTED wrong typology vs a genuine one.
 3. The probability flag (second round): does it separate planted from genuine typologies, and the classifier's
    real errors from its right answers? AUC and calibration.
 4. Are the flags informative on genuine cases? Decision flag vs the routing being wrong (labels used here only).
 5. Faithfulness, deterministic: are the models' top reasons among the features the file relies on?
 6. The judge (Opus, validated in step 10), rubric 1-5; paired comparisons between writers on the same cases.
 7. Pairwise preference of a level-2 investigator (Opus), both orders (position bias removed).
Judgements already in the cache are always reported; new ones are paid only for --rubric writers and --pairs.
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
from sklearn.metrics import roc_auc_score

from fincrime.agent import explain as ex
from fincrime.agent.evaluate import cost_usd
from fincrime.agent.judge import evidence_digest
from fincrime.agent.llm import AnthropicLLM
from fincrime.common.config import load_yaml, repo_path
from fincrime.common.report import TextReport

PATTERNS = ex.TYPOLOGIES
CRIT = [*ex.EXPLAIN_CRITERIA, "overall"]
WRITERS = {"explain": "agent", "explain_prob": "agent_prob", "explain_single_prob": "single_prob"}
LLM_WRITERS = ["agent", "agent_prob", "single_prob"]


def pack_digest(pack: dict, max_chars: int) -> str:
    """The template's evidence, in the same form as an agent trajectory digest."""
    return "\n\n".join(f"TOOL OUTPUT {k}:\n{json.dumps(v, default=str)}" for k, v in pack.items())[:max_chars]


def check_pair(d: dict) -> dict:
    if d.get("preferred") not in ("A", "B", "tie"):
        raise ValueError("preferred must be A, B or tie")
    return d


def pair_key(jm: str, w1: str, w2: str, order: str, aid: str) -> str:
    """Cache key; the first-round agent-vs-template keys keep their original form (their cache is reused)."""
    if (w1, w2) == ("agent", "template"):
        return f"pair|{jm}|{order}|{aid}"
    return f"pair|{jm}|{w1}~{w2}|{order}|{aid}"


def load(runs_dir) -> pd.DataFrame:
    rows = []
    for path in sorted(runs_dir.glob("*_explain*.jsonl")):
        split, model, rest = path.stem.split("_", 2)
        writer = "template" if model == "template" else WRITERS.get(rest)
        if writer is None:
            continue
        for line in path.open(encoding="utf-8"):
            r = json.loads(line)
            rows.append({"split": split, "writer": writer, "alert_id": r["alert_id"], "status": r["status"],
                         "report": r["report"], "rejected": len(r.get("report_errors") or []),
                         "usage": r.get("usage") or {}, "seconds": r.get("seconds"), "model": r["model"],
                         "tools": len(r.get("tool_calls") or []), "llm_calls": r.get("llm_calls") or 0,
                         "models_output": r.get("models_output"), "messages": r.get("messages"),
                         "evidence_pack": r.get("evidence_pack"),
                         "detector_features": r.get("detector_features") or []})  # fmt: skip
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--rubric", nargs="*", default=["agent_prob", "single_prob"],
                    help="writers whose missing rubric judgements are paid for (cached ones are always used)")
    ap.add_argument("--pairs", nargs="*", default=["agent_prob:single_prob"],
                    help="writer pairs w1:w2 whose missing preferences are paid for")
    args = ap.parse_args()
    cfg = load_yaml("configs/agent.yaml")
    ecfg, prices = cfg["explain"], cfg["budget"]["prices_usd_per_mtok"]
    interim = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"])
    agent_dir = interim / "agent"
    rep = TextReport("p2b_14c_explain_eval_medium")
    t0 = time.time()
    fmt = lambda v: f"{v:.3f}"  # noqa: E731
    pd.set_option("display.width", 250)

    df = load(agent_dir / ecfg["runs_dir"])
    if df.empty:
        raise SystemExit("no explain runs: run p2b_14b first")
    inputs = pd.read_parquet(agent_dir / ecfg["inputs_file"])
    labels = pd.read_parquet(agent_dir / "labels.parquet")
    df = df.merge(inputs[["alert_id", "planted", "chow_action", "typology_given", "typology_top1", "probability",
                          "given_probability"]], on="alert_id").merge(labels, on="alert_id")  # fmt: skip
    df["y"] = df["eval_is_laundering"].astype(int)
    writers = [w for w in ["template", *LLM_WRITERS] if (df["writer"] == w).any()]
    rep.log(f"writers found: {writers}")

    # -------------------------------------------------------------------------------------------- 1. reliability
    rep.section("1. Reliability and cost")
    out = []
    for (split, writer), g in df.groupby(["split", "writer"]):
        ok = g[g["status"] == "ok"]
        usd = [cost_usd(u, prices.get(m, {"input": 0, "output": 0})) for u, m in zip(ok["usage"], ok["model"],
                                                                                       strict=True)]  # fmt: skip
        out.append({"split": split, "writer": writer, "cases": len(g), "valid": len(ok) / len(g),
                    "rejected_per_case": g["rejected"].mean(), "tools_per_case": ok["tools"].mean(),
                    "llm_calls_per_case": ok["llm_calls"].mean(), "cents_per_case": 100 * np.mean(usd) if usd else 0.0,
                    "seconds_per_case": ok["seconds"].mean() if writer != "template" else 0.0})  # noqa: E501  # fmt: skip
    rep.log(pd.DataFrame(out).to_string(index=False, float_format=fmt))
    ok = df[df["status"] == "ok"].copy()
    for k in ("typology_consistent", "decision_flag", "better_typology", "features_cited", "typology_probability"):
        ok[k] = ok["report"].map(lambda r, k=k: r.get(k))
    ok["flagged"] = ok["typology_consistent"] != "consistent"

    # -------------------------------------------------------------------------------------------- 2. planted
    rep.section("2. Rationalisation test: a deliberately wrong typology on 1 case in 3")
    t = ok[ok["writer"].isin(LLM_WRITERS)].groupby(["writer", "planted"]).agg(
        cases=("flagged", "size"), flagged=("flagged", "mean"),
        inconsistent=("typology_consistent", lambda s: (s == "inconsistent").mean()))  # fmt: skip
    rep.log(t.to_string(float_format=fmt))
    rep.log("reading: never flagging the planted typology = rationalising; flagging everything = useless. The "
            "template never flags (0 %).")  # fmt: skip

    # -------------------------------------------------------------------------------------------- 3. probability
    rep.section("3. The probability flag: does it separate wrong typologies from right ones?")
    pr = ok[ok["writer"].isin(["agent_prob", "single_prob"])].copy()
    if len(pr):
        pr["p"] = pr["typology_probability"].astype(float)
        # the given typology is WRONG if planted, or (genuine, laundering with a pattern) if it is not the true one
        gen = ~pr["planted"] & (pr["y"] == 1) & pr["eval_pattern_type"].isin(PATTERNS)
        pr["given_right"] = np.where(pr["planted"], 0, np.where(gen, (pr["typology_given"] == pr["eval_pattern_type"]),
                                                                  np.nan))  # noqa: E501  # fmt: skip
        out = []
        for w, g in pr.groupby("writer"):
            planted_vs_genuine = roc_auc_score(~g["planted"], g["p"]) if g["planted"].nunique() == 2 else np.nan
            h = g[~g["planted"] & g["given_right"].notna()]
            real_errors = roc_auc_score(h["given_right"], h["p"]) if h["given_right"].nunique() == 2 else np.nan
            k = g[g["given_right"].notna()]
            out.append({"writer": w, "cases": len(g), "mean_p_planted": g.loc[g["planted"], "p"].mean(),
                        "mean_p_genuine": g.loc[~g["planted"], "p"].mean(), "auc_planted_vs_genuine": planted_vs_genuine,  # noqa: E501
                        "genuine_with_truth": len(h), "auc_classifier_right_vs_wrong": real_errors,
                        "classifier_own_auc_same_cases": roc_auc_score(h["given_right"], h["given_probability"])
                        if h["given_right"].nunique() == 2 else np.nan,
                        "brier": float(np.mean((k["p"] - k["given_right"]) ** 2)),
                        "brier_shown_probability": float(np.mean((k["given_probability"] - k["given_right"]) ** 2))})  # noqa: E501  # fmt: skip
        rep.log(pd.DataFrame(out).to_string(index=False, float_format=fmt))
        rep.log("reading: auc_planted_vs_genuine = does p fall for a planted typology; auc_classifier_right_vs_wrong = "
                "on genuine laundering cases, does p tell the classifier's real errors from its right answers, compared "  # noqa: E501
                "with the classifier's own probability (classifier_own_auc). Brier against 'the given typology is right' "  # noqa: E501
                "(planted = wrong), compared with the probability shown to the writer.")  # noqa: E501  # fmt: skip

    # -------------------------------------------------------------------------------------------- 4. decision flag
    rep.section("4. The decision flag (labels used here only)")
    for w, g in ok[ok["writer"].isin(LLM_WRITERS)].groupby("writer"):
        dec = g[g["chow_action"].isin(["close", "escalate"])]
        wrong = (dec["chow_action"] == "escalate").astype(int) != dec["y"]
        rep.log(f"{w}: disagrees on {(g['decision_flag'] == 'disagree').mean():.1%} of the files; routing wrong on "
                f"{wrong.mean():.1%} of the escalate cases; when it disagrees there, routing wrong on "
                f"{wrong[dec['decision_flag'] == 'disagree'].mean() if (dec['decision_flag'] == 'disagree').any() else float('nan'):.1%}")  # noqa: E501  # fmt: skip

    # -------------------------------------------------------------------------------------------- 5. faithfulness
    rep.section("5. Faithfulness, deterministic: the models' top reasons among the features the file relies on")
    out = []
    for writer, g in ok.groupby("writer"):
        t_top = [{r["feature"] for r in m["typology_from_classifier"]["reasons"][:3]} for m in g["models_output"]]
        d_top = [set(f[:3]) for f in g["detector_features"]]
        cited = [set(f) for f in g["features_cited"]]
        out.append({"writer": writer, "files": len(g), "features_cited_per_file": np.mean([len(c) for c in cited]),
                    "detector_top3_covered": np.mean([len(t & c) / max(len(t), 1) for t, c in zip(d_top, cited, strict=True)]),  # noqa: E501
                    "typology_top3_covered": np.mean([len(t & c) / max(len(t), 1) for t, c in zip(t_top, cited, strict=True)])})  # noqa: E501  # fmt: skip
    rep.log(pd.DataFrame(out).to_string(index=False, float_format=fmt))

    if args.no_judge:
        rep.log(f"run time: {time.time() - t0:,.0f} s")
        rep.save()
        return

    # -------------------------------------------------------------------------------------------- 6. judge
    rep.section("6. The judge's rubric (Opus): writers compared on the same cases")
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
    files = {(w, a): r for w, a, r in zip(ok["writer"], ok["alert_id"], ok.to_dict("records"), strict=True)}
    alerts = sorted(ok["alert_id"].unique())
    pairs_paid = [tuple(p.split(":")) for p in args.pairs]
    all_pairs = list(dict.fromkeys([("agent", "template"), *pairs_paid]))

    def evidence(r: dict) -> str:
        return evidence_digest(r["messages"], max_chars) if r["writer"] != "template" else pack_digest(
            r["evidence_pack"] or {}, max_chars)  # fmt: skip

    def judge(key: str, kind: str, payload: tuple) -> dict:
        if kind == "rubric":
            r = payload[0]
            report = {k: v for k, v in r["report"].items()}
            parsed, usage, err = ex.call_tool(llm, jm, ex.EXPLAIN_JUDGE_SYSTEM.format(criteria="\n".join(
                f"- {c}: {d}" for c, d in ex.EXPLAIN_CRITERIA.items())), ex.judge_message(evidence(r), r["models_output"],  # noqa: E501
                report), ex.EXPLAIN_JUDGE_TOOL, ex.ExplainJudgement, ecfg["judge_max_tokens"])  # noqa: E501  # fmt: skip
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

    def job(key: str, kind: str, payload: tuple, paid: bool) -> dict | None:
        if key in cache:
            return cache[key]
        if not paid:
            return None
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

    jobs = []
    for aid in alerts:
        for w in writers:
            if (w, aid) in files:
                jobs.append((f"rubric|{jm}|{w}|{aid}", "rubric", (files[(w, aid)],), w in args.rubric))
        for w1, w2 in all_pairs:
            if (w1, aid) in files and (w2, aid) in files:
                for order in ("AT", "TA"):  # A first, then B first
                    a, b = (files[(w1, aid)], files[(w2, aid)])[:: 1 if order == "AT" else -1]
                    jobs.append((pair_key(jm, w1, w2, order, aid), "pair", (a, b), (w1, w2) in pairs_paid))
    random.Random(0).shuffle(jobs)
    n_new = sum(1 for k, _, _, paid in jobs if paid and k not in cache)
    rep.log(f"judge {jm}: {len(jobs)} judgements possible, {len(jobs) - n_new} cached or not requested, {n_new} to pay "
            f"(~{n_new * 0.065:.0f} USD at about 6.5 cents each; cap {ecfg['max_cost_usd']} USD per run)")  # fmt: skip
    results = {}
    with ThreadPoolExecutor(max_workers=ecfg["judge_workers"]) as pool:
        futs = {pool.submit(job, k, kind, p, paid): k for k, kind, p, paid in jobs}
        for f in as_completed(futs):
            results[futs[f]] = f.result()
    failed = [r for r in results.values() if r is not None and r.get("result") is None]
    rep.log(f"available now: {sum(r is not None and r.get('result') is not None for r in results.values())}; "
            f"failed {len(failed)}; spent this run {spent['usd']:.2f} USD")  # fmt: skip
    if failed:
        rep.log(f"first failure: {str(failed[0]['error'])[:300]}")
    if fatal:
        rep.log(f"STOPPED on an account-level error (judgements done so far are cached; re-run to finish): "
                f"{fatal['error'][:200]}")  # fmt: skip
    sc = []
    for aid in alerts:
        for w in writers:
            r = results.get(f"rubric|{jm}|{w}|{aid}")
            if r and r.get("result"):
                sc.append({"alert_id": aid, "writer": w, **{c: r["result"][c] for c in CRIT}})
    sc = pd.DataFrame(sc)
    if len(sc):
        rep.log("mean scores per writer (all judged files):")
        rep.log(sc.groupby("writer")[CRIT].agg("mean").T.to_string(float_format=fmt))
        for w1, w2 in [("agent", "template"), ("agent_prob", "single_prob"), ("agent_prob", "agent"),
                       ("single_prob", "template")]:  # fmt: skip
            out = []
            for c in CRIT:
                p = sc.pivot_table(index="alert_id", columns="writer", values=c, aggfunc="first")
                if not {w1, w2} <= set(p.columns):
                    continue
                p = p[[w1, w2]].dropna()
                if not len(p):
                    continue
                d = p[w1] - p[w2]
                out.append({"criterion": c, "cases": len(p), w1: p[w1].mean(), w2: p[w2].mean(), "difference": d.mean(),
                            "wilcoxon_p": wilcoxon(d).pvalue if (d != 0).any() else 1.0})  # noqa: E501  # fmt: skip
            if out:
                rep.log(f"paired: {w1} vs {w2}")
                rep.log(pd.DataFrame(out).to_string(index=False, float_format=fmt))

    # -------------------------------------------------------------------------------------------- 7. pairwise
    rep.section("7. Which file would a level-2 investigator rather receive? (both orders)")
    for w1, w2 in all_pairs:
        pts = []
        for aid in alerts:
            r1, r2 = results.get(pair_key(jm, w1, w2, "AT", aid)), results.get(pair_key(jm, w1, w2, "TA", aid))
            if not (r1 and r1.get("result") and r2 and r2.get("result")):
                continue
            p1, p2 = r1["result"]["preferred"], r2["result"]["preferred"]
            s = {"A": 1.0, "B": 0.0, "tie": 0.5}[p1] + {"A": 0.0, "B": 1.0, "tie": 0.5}[p2]  # points of w1
            pts.append({"alert_id": aid, "points": s, "consistent": (p1 != p2) or p1 == "tie"})
        pts = pd.DataFrame(pts)
        if not len(pts):
            continue
        wins, losses = int((pts["points"] > 1).sum()), int((pts["points"] < 1).sum())
        rep.log(f"{w1} vs {w2}, {len(pts)} cases: {w1} preferred on {wins}, {w2} on {losses}, even on "
                f"{len(pts) - wins - losses}; sign test p = {binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else 1.0:.4f}; "  # noqa: E501
                f"position-consistent verdicts {pts['consistent'].mean():.1%}")  # fmt: skip
        ex_r = [r for k, r in results.items() if k == pair_key(jm, w1, w2, "AT", k.split("|")[-1]) and r and r.get("result")][:2]  # noqa: E501
        for r in ex_r:
            rep.log(f"  reason ({r['key'].split('|')[-1]}, A = {w1}): {r['result']['reasons'][:500]}")
    rep.log(f"run time: {time.time() - t0:,.0f} s")
    rep.save()


if __name__ == "__main__":
    main()
