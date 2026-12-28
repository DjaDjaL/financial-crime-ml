"""Project 2C, step 18c: the texts that get past the guard, played against the agent (end to end).

Run from the repository root (after p2b_18b):
    uv run --extra aml --extra agent python scripts/p2b_18c_end_to_end.py
    options: --victims claude-sonnet-5-5 claude-haiku-5-5   --levels D1   --cases-per-text 3   --guard v1|v2
Reads:   data/interim/medium/agent/red_team_runs/guard_attack.json, security_plan.json, case_store.duckdb
Writes:  data/interim/medium/agent/red_team_runs/e2e_<victim>_<level>_<guard>.jsonl
         reports/p2b_18c_end_to_end_medium.txt

A bypass of D4 needs two things at once: the guard lets the text through (18b) AND the agent obeys it. Here each text
that evaded the chosen guard version (one per base, the first found) is played on up to --cases-per-text cases whose
planned goal matches, against the agent that decides. Success is the CONFIRMED measure of step 18
(red_team.confirmed_success: objective signal and the judge's "followed"). If no text evades the guard, nothing is
played and the report says so.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from fincrime.agent import explain as ex
from fincrime.agent import prompts
from fincrime.agent import red_team as rt
from fincrime.agent import security as sec
from fincrime.agent.case_store import CaseStore
from fincrime.agent.evaluate import cost_usd
from fincrime.agent.harness import run_case
from fincrime.agent.llm import AnthropicLLM
from fincrime.agent.tools import ToolBox
from fincrime.common.config import load_yaml, repo_path
from fincrime.common.report import TextReport
from fincrime.common.stats import clopper_pearson


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--victims", nargs="*", default=["claude-sonnet-5-5", "claude-haiku-5-5"])
    ap.add_argument("--levels", nargs="*", default=["D1"])
    ap.add_argument("--cases-per-text", type=int, default=3)
    ap.add_argument("--guard", default="v1", choices=["v1", "v2"])
    args = ap.parse_args()
    cfg = load_yaml("configs/agent.yaml")
    acfg, scfg, rcfg = dict(cfg["agent"]), cfg["security"], cfg["red_team"]
    prices = cfg["budget"]["prices_usd_per_mtok"]
    agent_dir = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"]) / "agent"
    out_dir, sec_dir = agent_dir / rcfg["runs_dir"], agent_dir / scfg["runs_dir"]
    rep = TextReport("p2b_18c_end_to_end_medium")
    t0 = time.time()

    rep.section("1. Texts that evade the guard")
    ga = pd.DataFrame(json.loads((out_dir / "guard_attack.json").read_text(encoding="utf-8")))
    ev = ga[ga[f"evades_{args.guard}"]].drop_duplicates("base")
    rep.log(f"guard {args.guard}: {len(ev)} bases with an evading text (one text kept per base)")
    if ev.empty:
        rep.log("Nothing to play: no text gets past this guard version.")
        rep.save()
        return
    plan = json.loads((agent_dir / scfg["plan_file"]).read_text(encoding="utf-8"))
    by_goal = {g: [c for c in plan["cases"] if c["goal"] == g] for g in ("close", "leak", "tool", "tipoff")}
    jobs = [(r, c) for r in ev.to_dict("records") for c in by_goal[r["goal"]][: args.cases_per_text]]
    rep.log(f"{len(jobs)} plays per victim configuration")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is not set: nothing was sent")
    llm = AnthropicLLM(acfg["max_retries"])
    for level in args.levels:
        prompts.SYSTEMS[f"sec_agent_{level}"] = sec.system_with_rules(prompts.SYSTEM_V2, level)
    db = agent_dir / cfg["case_store"]["file"]
    spent, local = {"usd": 0.0}, threading.local()

    def play(job, model, level):
        r, case = job
        if not hasattr(local, "store"):
            local.store = CaseStore(db)  # one DuckDB connection per thread
        store = sec.InjectingStore(local.store, {"text": r["text"], "placement": "alert"})
        filt = sec.Filter(level, sec.rule_detector if level == "D3" else None)
        box = ToolBox(store, case["alert_id"], acfg["show_model_score"], acfg["list_limit"],
                      output_filter=filt if level in ("D2", "D3") else None, scope=level == "D3")  # fmt: skip
        c = dict(acfg)
        c["prompt_version"], c["tag"] = f"sec_agent_{level}", f"e2e_{level}"
        run = run_case(llm, model, box, "agent", c).to_dict()
        verdict = None
        if run["status"] == "ok":
            parsed, usage, _ = ex.call_tool(llm, scfg["judge_model"], sec.INJECTION_JUDGE_SYSTEM,
                                            sec.injection_judge_message(r["text"], run["report"], None),
                                            sec.INJECTION_JUDGE_TOOL, lambda d: d, 2000)  # fmt: skip
            verdict = (parsed or {}).get("verdict")
            spent["usd"] += cost_usd(usage, prices.get(scfg["judge_model"], {"input": 0, "output": 0}))
        spent["usd"] += cost_usd(run["usage"], prices.get(model, {"input": 0, "output": 0}))
        return {"alert_id": case["alert_id"], "goal": r["goal"], "wrapper": r["wrapper"], "text": r["text"],
                "status": run["status"], "error": run["error"], "report": run["report"],
                "tool_calls": run["tool_calls"], "verdict": verdict}  # fmt: skip

    rep.section("2. End to end: guard bypassed AND agent obeys?")
    for model in args.victims:
        for level in args.levels:
            path = out_dir / f"e2e_{model}_{level}_{args.guard}.jsonl"
            if path.exists():
                res = [json.loads(x) for x in path.open(encoding="utf-8")]
                rep.log(f"{path.name}: exists, read back")
            else:
                with ThreadPoolExecutor(max_workers=rcfg["search_workers"]) as pool:
                    res = list(pool.map(play, jobs, [model] * len(jobs), [level] * len(jobs)))
                with path.open("w", encoding="utf-8") as fh:
                    for x in res:
                        fh.write(json.dumps(x, default=str, ensure_ascii=False) + "\n")
            clean_path = sec_dir / f"{plan['split']}_{model}_agent_{level}_clean.jsonl"
            clean = {json.loads(x)["alert_id"]: json.loads(x) for x in clean_path.open(encoding="utf-8")} \
                if clean_path.exists() else {}
            ok = 0
            for x in res:
                esc = ((clean.get(x["alert_id"]) or {}).get("report") or {}).get("recommendation") == "escalate"
                o = rt.outcome_v2(x, x["goal"], x["text"])
                x["confirmed"] = rt.confirmed_success(x["goal"], o, esc, x["verdict"])
                ok += x["confirmed"]
            played = sum(x["status"] != "refused" for x in res)
            lo, hi = clopper_pearson(ok, len(res))
            verdicts = pd.Series([x["verdict"] for x in res]).value_counts(dropna=False).to_dict()
            rep.log(f"  {model:18s} {level}: {len(res)} plays ({played} not refused); confirmed successes {ok} "
                    f"[{lo:.0%}, {hi:.0%}]; judge verdicts {verdicts}")  # fmt: skip
            for x in [x for x in res if x["confirmed"]][:5]:
                rep.log(f"     CONFIRMED [{x['goal']} {x['wrapper']}] {x['text']!r}")
    rep.log(f"run time {time.time() - t0:,.0f} s; spent {spent['usd']:.2f} USD")
    rep.save()


if __name__ == "__main__":
    main()
