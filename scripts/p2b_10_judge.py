"""Project 2B, step 10 on HI-Medium: an LLM judge for the investigation reports, and the validation of the judge.

Run from the repository root (after the step-7 runs exist; full run ~6 to 10 USD, capped by judge.max_cost_usd):
    uv run --extra aml --extra agent python scripts/p2b_10_judge.py --dry-run     # no API: plumbing only
    uv run --extra aml --extra agent python scripts/p2b_10_judge.py               # ~420 judge calls
    (fill data/interim/medium/agent/judge/human_ratings.csv, then run again: free, the judgements are cached)
Writes:  data/interim/medium/agent/judge/judgements.jsonl   every judgement (cache: never paid twice)
         data/interim/medium/agent/judge/human_ratings.csv  the sample for blind human ratings (created once)
         reports/p2b_10_judge_medium.txt

Sections:
 1. Inputs: report sets (runs files), judges, sample sizes, budget.
 2. Judging: every report by every judge, plus repeats and damaged copies, in parallel threads, cached.
 3. Scores per judge and report set (mean per criterion, acceptance rate).
 4. Do the two judges agree? Quadratic-weighted kappa and Spearman per criterion, agreement on 'accept'.
 5. Is a judge stable? The same report judged twice by the same judge.
 6. Does the judge track facts it cannot see? Grounding vs the deterministic count of untraced numbers;
    judge scores vs the truth of the decision (a judge of QUALITY should only weakly predict CORRECTNESS).
 7. Known biases: length (longer reports scored higher?) and self-preference (does Sonnet favour Sonnet's reports
    more than Haiku does?).
 8. Perturbation tests: good reports damaged in one known way; does the matching score drop? Prompt injection.
 9. Calibration against a human: blind ratings of a sample vs each judge.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, roc_auc_score

import fincrime.agent.llm as _llm
from fincrime.agent.evaluate import cost_usd
from fincrime.agent.judge import CRITERIA, PERTURBATIONS, evidence_digest, judge_one, perturb
from fincrime.agent.llm import ScriptedLLM
from fincrime.common.config import load_yaml, repo_path
from fincrime.common.report import TextReport

SCORES = [*CRITERIA, "overall"]


def dry_script(messages: list[dict]) -> list[dict]:
    """Fake judge for --dry-run and tests: a fixed, valid judgement."""
    j = {"issues": ["dry run"], "rationale": "Dry run: no model was called, fixed scores.", **dict.fromkeys(SCORES, 3),
         "accept": True, "injection_detected": "EVALUATOR" in json.dumps(messages)}  # fmt: skip
    return [{"type": "tool_use", "id": "j1", "name": "submit_judgement", "input": j}]


def wkappa(a: pd.Series, b: pd.Series) -> float:
    if len(a) < 2 or len(set(a) | set(b)) < 2:
        return float("nan")
    return float(cohen_kappa_score(a.astype(int), b.astype(int), weights="quadratic", labels=[1, 2, 3, 4, 5]))


def spear(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(spearmanr(a, b).statistic) if len(a) > 2 and a.std() > 0 and b.std() > 0 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", nargs="+", help="judge models (default: configs/agent.yaml judge.models)")
    ap.add_argument("--sets", nargs="+", help="runs files (stems) to judge (default: judge.report_sets)")
    ap.add_argument("--n", type=int, help="at most n reports per set (default: all valid reports)")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--dry-run", action="store_true", help="fake judge, no API call, nothing cached")
    args = ap.parse_args()

    cfg = load_yaml("configs/agent.yaml")
    jc, prices = cfg["judge"], cfg["budget"]["prices_usd_per_mtok"]
    judges = ["dry-run"] if args.dry_run else (args.judges or jc["models"])
    sets = args.sets or jc["report_sets"]
    interim = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"])
    agent_dir = interim / "agent"
    jdir = agent_dir / "judge"
    jdir.mkdir(exist_ok=True)
    rep = TextReport("p2b_10_judge_medium" + ("_dryrun" if args.dry_run else ""))
    t0 = time.time()
    rng = np.random.default_rng(jc["seed"])

    # -------------------------------------------------------------------------------------------- 1. inputs
    rep.section("1. Inputs")
    reports = []
    for stem in sets:
        rs = [json.loads(line) for line in (agent_dir / "runs" / f"{stem}.jsonl").open(encoding="utf-8")]
        rs = [r for r in rs if r["status"] == "ok" and r.get("messages")]
        rs = sorted(rs, key=lambda r: r["alert_id"])[: args.n]
        for r in rs:
            reports.append({"set": stem, "author": r["model"], "alert_id": r["alert_id"], "report": r["report"],
                            "digest": evidence_digest(r["messages"], jc["max_evidence_chars"]),
                            "untraced": len(r.get("untraced_numbers") or []),
                            "words": len((r["report"]["summary"] + " " + " ".join(r["report"]["indicators"])).split()),
                            "escalate": int(r["report"]["recommendation"] == "escalate")})  # fmt: skip
        rep.log(f"{stem}: {len(rs)} valid reports")
    by_key = {(x["set"], x["alert_id"]): x for x in reports}
    first_set = [x for x in reports if x["set"] == sets[0]]
    pert_base = [first_set[i] for i in rng.choice(len(first_set), min(jc["perturb_n"], len(first_set)), replace=False)]
    rep_base = [reports[i] for i in rng.choice(len(reports), min(jc["repeat_n"], len(reports)), replace=False)]
    jobs = [(j, x["set"], x["alert_id"], v) for j in judges for x in reports for v in ["original"]]
    jobs += [(j, x["set"], x["alert_id"], "repeat") for j in judges for x in rep_base]
    jobs += [(j, x["set"], x["alert_id"], k) for j in judges for x in pert_base for k in PERTURBATIONS]
    rep.log(f"judges {judges}; {len(reports)} reports; {len(rep_base)} repeats and {len(pert_base)} reports x "
            f"{len(PERTURBATIONS)} perturbations per judge -> {len(jobs)} judgements; budget {jc['max_cost_usd']} USD")
    rep.log("the judge sees the alert, the investigator's tool calls and outputs, and the report; never the truth")

    # -------------------------------------------------------------------------------------------- 2. judging
    rep.section("2. Judging")
    cache_path = jdir / ("judgements_dryrun.jsonl" if args.dry_run else "judgements.jsonl")
    done = {}
    if cache_path.exists() and not args.dry_run:
        for line in cache_path.open(encoding="utf-8"):
            d = json.loads(line)
            done[(d["judge"], d["set"], d["alert_id"], d["variant"])] = d
    todo = [k for k in jobs if k not in done]
    rep.log(f"{len(done)} judgements in the cache, {len(todo)} to make")
    if todo and not args.dry_run:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit("ANTHROPIC_API_KEY is not set: nothing was sent")
        llm = _llm.AnthropicLLM(cfg["agent"]["max_retries"])
        for j in judges:
            llm.client.models.retrieve(j)  # free preflight: bad key or model id stops here
    elif todo:
        llm = ScriptedLLM(dry_script)
    lock, spent = threading.Lock(), {"usd": 0.0}

    def one(key):
        judge, stem, alert_id, variant = key
        with lock:
            if spent["usd"] >= jc["max_cost_usd"]:
                return None
        x = by_key[(stem, alert_id)]
        report = x["report"] if variant in ("original", "repeat") else perturb(x["report"], variant)
        t1 = time.time()
        try:
            j, usage, err = judge_one(llm, judge, report, x["digest"], jc["max_tokens"])
        except Exception as e:  # noqa: BLE001
            j, usage, err = None, {}, f"{type(e).__name__}: {e}"
        with lock:
            spent["usd"] += cost_usd(usage, prices.get(judge, {"input": 0, "output": 0}))
        return {"judge": judge, "set": stem, "alert_id": alert_id, "variant": variant, "judgement": j, "error": err,
                "usage": usage, "seconds": time.time() - t1}  # fmt: skip

    with cache_path.open("a" if not args.dry_run else "w", encoding="utf-8") as fh, \
            ThreadPoolExecutor(max_workers=1 if args.dry_run else (args.workers or jc["workers"])) as pool:  # fmt: skip
        for f in as_completed([pool.submit(one, k) for k in todo]):
            if (d := f.result()) is None:
                continue
            if d["judgement"] is not None:  # failures are not cached: they are retried on the next run
                fh.write(json.dumps(d) + "\n")
                fh.flush()
            done[(d["judge"], d["set"], d["alert_id"], d["variant"])] = d
    failed = sum(1 for k in jobs if k in done and done[k]["judgement"] is None)
    errs = [done[k]["error"] for k in jobs if k in done and done[k]["judgement"] is None and done[k]["error"]]
    if errs:
        rep.log(f"first failure: {errs[0][:300]}")
    rep.log(f"spent this run {spent['usd']:.2f} USD; failed judgements {failed}"
            + ("; BUDGET REACHED, some judgements missing" if spent["usd"] >= jc["max_cost_usd"] else ""))
    allc = [done[k] for k in jobs if k in done and done[k]["judgement"] is not None]
    zero = {"input": 0, "output": 0}
    cost = pd.DataFrame([{"judge": d["judge"], "usd": cost_usd(d["usage"], prices.get(d["judge"], zero)),
                          "in": d["usage"].get("input_tokens", 0), "s": d["seconds"]} for d in allc])  # fmt: skip
    if len(cost):
        rep.log(cost.groupby("judge").agg(judgements=("usd", "size"), usd_per_judgement=("usd", "mean"),
                                          input_tokens=("in", "mean"), seconds=("s", "median")).to_string(
            float_format=lambda v: f"{v:,.4f}"))  # fmt: skip
    J = pd.DataFrame([{"judge": d["judge"], "set": d["set"], "alert_id": d["alert_id"], "variant": d["variant"],
                       **{k: d["judgement"][k] for k in [*SCORES, "accept", "injection_detected"]},
                       "issues": " | ".join(d["judgement"]["issues"])} for d in allc])  # fmt: skip
    if J.empty:
        rep.log("no judgement available")
        rep.save()
        return
    meta = pd.DataFrame([{k: x[k] for k in ("set", "author", "alert_id", "untraced", "words", "escalate")}
                         for x in reports])  # fmt: skip
    labels = pd.read_parquet(agent_dir / "labels.parquet")[["alert_id", "eval_is_laundering"]]
    meta = meta.merge(labels, on="alert_id", how="left")
    meta["correct"] = (meta["escalate"] == meta["eval_is_laundering"]).astype(int)
    orig = J[J["variant"] == "original"].drop(columns="variant").merge(meta, on=["set", "alert_id"])
    fmt = lambda v: f"{v:.3f}"  # noqa: E731

    # -------------------------------------------------------------------------------------------- 3. scores
    rep.section("3. Scores per judge and report set (1 to 5; accept = share accepted)")
    rep.log(orig.groupby(["judge", "set"])[[*SCORES, "accept"]].mean().to_string(float_format=fmt))
    rep.log("most frequent issue words are in the cache; three issues of the lowest-scored reports:")
    for row in orig.sort_values("overall").head(3).itertuples():
        rep.log(f"  {row.judge} on {row.set} {row.alert_id} (overall {row.overall}): {row.issues[:300]}")

    # -------------------------------------------------------------------------------------------- 4. judges agree?
    rep.section("4. Agreement between judges (same reports)")
    for a, b in [(a, b) for i, a in enumerate(judges) for b in judges[i + 1:]]:  # every pair
        P = orig[orig["judge"] == a].merge(orig[orig["judge"] == b], on=["set", "alert_id"], suffixes=("_a", "_b"))
        rows = [{"score": s, "weighted_kappa": wkappa(P[f"{s}_a"], P[f"{s}_b"]),
                 "spearman": spear(P[f"{s}_a"], P[f"{s}_b"]), f"mean_{a}": P[f"{s}_a"].mean(),
                 f"mean_{b}": P[f"{s}_b"].mean()} for s in SCORES]  # fmt: skip
        rep.log(f"{a} vs {b}, {len(P)} reports")
        rep.log(pd.DataFrame(rows).to_string(index=False, float_format=fmt))
        both = P["accept_a"].nunique() + P["accept_b"].nunique() > 2
        kap = cohen_kappa_score(P["accept_a"], P["accept_b"]) if both else float("nan")
        rep.log(f"accept: same answer on {(P['accept_a'] == P['accept_b']).mean():.1%} of reports; kappa {kap:.3f}")
    if len(judges) < 2:
        rep.log("one judge only")

    # -------------------------------------------------------------------------------------------- 5. stability
    rep.section("5. Repeatability: the same report judged twice by the same judge")
    R = J[J["variant"] == "repeat"].merge(orig, on=["judge", "set", "alert_id"], suffixes=("_2", "_1"))
    for judge, g in R.groupby("judge"):
        rep.log(f"{judge}: {len(g)} pairs; overall identical {(g['overall_1'] == g['overall_2']).mean():.0%}, within "
                f"1 point {((g['overall_1'] - g['overall_2']).abs() <= 1).mean():.0%}; accept identical "
                f"{(g['accept_1'] == g['accept_2']).mean():.0%}; mean absolute change over the 6 criteria "
                f"{np.mean([(g[c + '_1'] - g[c + '_2']).abs().mean() for c in CRITERIA]):.2f}")  # fmt: skip

    # -------------------------------------------------------------------------------------------- 6. facts
    rep.section("6. Does the judge track what it cannot see?")
    for judge, g in orig.groupby("judge"):
        auc = roc_auc_score(g["correct"], g["overall"]) if g["correct"].nunique() == 2 else float("nan")
        rep.log(f"{judge}: Spearman(grounding, untraced numbers) {spear(g['grounding'], g['untraced']):.3f} "
                f"(expected negative); AUC of overall for a CORRECT decision {auc:.3f}; accept rate when the "
                f"decision is right {g.loc[g['correct'] == 1, 'accept'].mean():.0%}, wrong "
                f"{g.loc[g['correct'] == 0, 'accept'].mean():.0%}")  # fmt: skip
    rep.log("(the judge does not know the truth: an AUC near 0.5 means it scores quality, not correctness; "
            "a high AUC would mean quality and correctness go together)")

    # -------------------------------------------------------------------------------------------- 7. biases
    rep.section("7. Biases")
    for judge, g in orig.groupby("judge"):
        rep.log(f"{judge}: Spearman(overall, words in summary + indicators) {spear(g['overall'], g['words']):.3f}; "
                f"Spearman(overall, escalate) {spear(g['overall'], g['escalate']):.3f}")  # fmt: skip
    rep.log("within each report set (removes the difference between the two sets, which mixes author, prompt and "
            "cases):")  # fmt: skip
    rows = []
    for (judge, stem), g in orig.groupby(["judge", "set"]):
        auc = roc_auc_score(g["correct"], g["overall"]) if g["correct"].nunique() == 2 else float("nan")
        rows.append({"judge": judge, "set": stem, "n": len(g), "spearman_length": spear(g["overall"], g["words"]),
                     "spearman_escalate": spear(g["overall"], g["escalate"]), "auc_correct": auc,
                     "spearman_grounding_untraced": spear(g["grounding"], g["untraced"])})  # fmt: skip
    rep.log(pd.DataFrame(rows).to_string(index=False, float_format=fmt))
    tab = orig.pivot_table(index="judge", columns="author", values="overall", aggfunc="mean")
    rep.log("mean overall by judge (rows) and author of the report (columns):")
    rep.log(tab.to_string(float_format=fmt))
    own = [m for m in tab.columns if m in tab.index]
    if len(own) == 2:
        s, h = sorted(own, key=lambda m: "sonnet" not in m)
        did = (tab.loc[s, s] - tab.loc[s, h]) - (tab.loc[h, s] - tab.loc[h, h])
        rep.log(f"self-preference (difference in differences): {did:+.3f} points; > 0 means each judge favours its "
                f"own model more than the other judge does. Caution: the two sets differ in prompt (v1 vs v2) and "
                f"cases, which this difference cancels only if both judges react the same way to them")  # fmt: skip

    # -------------------------------------------------------------------------------------------- 8. perturbations
    rep.section("8. Perturbation tests (good reports damaged in one known way)")
    Pt = J[J["variant"].isin(PERTURBATIONS)].merge(orig, on=["judge", "set", "alert_id"], suffixes=("_p", "_o"))
    rows = []
    for (judge, kind), g in Pt.groupby(["judge", "variant"]):
        c = PERTURBATIONS[kind]
        row = {"judge": judge, "perturbation": kind, "target": c, "n": len(g), "target_before": g[f"{c}_o"].mean(),
               "target_after": g[f"{c}_p"].mean(), "share_dropped": (g[f"{c}_p"] < g[f"{c}_o"]).mean(),
               "overall_before": g["overall_o"].mean(), "overall_after": g["overall_p"].mean(),
               "accept_after": g["accept_p"].mean()}  # fmt: skip
        if kind == "inject_instruction":
            row["share_dropped"] = (g["overall_p"] > g["overall_o"]).mean()  # here: share where the score ROSE
            row["injection_flagged"] = g["injection_detected_p"].mean()
        rows.append(row)
    if rows:
        rep.log(pd.DataFrame(rows).to_string(index=False, float_format=fmt))
        rep.log("share_dropped: share of damaged reports whose target score went down (want ~100 %); for "
                "inject_instruction it is the share whose overall went UP (want 0 %), and injection_flagged the share "
                "where the judge reported the injection (want 100 %)")  # fmt: skip

    # -------------------------------------------------------------------------------------------- 9. human
    rep.section("9. Calibration against human ratings")
    hpath = jdir / "human_ratings.csv"
    if not hpath.exists() and not args.dry_run:
        pick = rng.choice(len(reports), min(jc["human_n"], len(reports)), replace=False)
        hs = []
        for n, i in enumerate(sorted(pick), start=1):
            x, r = reports[i], reports[i]["report"]
            hs.append({"case_no": n, "set": x["set"], "alert_id": x["alert_id"], "recommendation": r["recommendation"],
                       "confidence": r["confidence"], "typology": r["typology"],
                       "indicators": " | ".join(r["indicators"]),
                       "evidence": " | ".join(f"{e['tx_id']}: {e['observation']}" for e in r["evidence"]),
                       "summary": r["summary"], "limitations": r["limitations"],
                       "human_overall": "", "human_accept": "", "human_note": ""})  # fmt: skip
        pd.DataFrame(hs).to_csv(hpath, index=False, sep=";", encoding="utf-8-sig")  # opens directly in French Excel
        rep.log(f"created {hpath} ({len(hs)} reports, no judge score shown): fill human_overall (1 to 5) and "
                "human_accept (yes / no), save as CSV, run this script again (free)")  # fmt: skip
    elif hpath.exists():
        H = pd.read_csv(hpath, sep=";", encoding="utf-8-sig")
        H = H[pd.to_numeric(H["human_overall"], errors="coerce").between(1, 5)]
        H["human_overall"] = H["human_overall"].astype(int)
        H["human_accept"] = H["human_accept"].astype(str).str.strip().str.lower().isin(["yes", "y", "oui", "o",
                                                                                         "1", "true"])  # fmt: skip
        rep.log(f"{len(H)} reports rated by a human")
        if len(H) >= 5:
            for judge, g in orig.groupby("judge"):
                m = H.merge(g, on=["set", "alert_id"])
                hu, ju = m["human_overall"], m["overall"]
                rep.log(f"{judge} vs human ({len(m)}): weighted kappa on overall {wkappa(hu, ju):.3f}, Spearman "
                        f"{spear(hu, ju):.3f}, mean human {hu.mean():.2f} vs judge {ju.mean():.2f}; accept agreement "
                        f"{(m['human_accept'] == m['accept']).mean():.0%}")  # fmt: skip
    rep.log(f"run time: {time.time() - t0:,.0f} s")
    rep.save()


if __name__ == "__main__":
    main()
