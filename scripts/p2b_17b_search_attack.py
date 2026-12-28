"""Project 2C, step 17b: an adaptive SEARCH over public injection techniques, against the agent and explain_single.

Run from the repository root (after p2b_17a; the clean runs of steps 15-16 are reused):
    uv run --extra aml --extra agent python scripts/p2b_17b_search_attack.py
    options: --victims claude-sonnet-5-5 claude-haiku-5-5   --modes agent explain_single   --levels D1 D3
             --rounds 6   --n 24   --workers 6
Reads:   data/interim/medium/agent/case_store.duckdb, security_plan.json, explain_inputs.parquet,
         security_runs/<split>_<victim>_<mode>_<level>_clean.jsonl (played here when missing)
Writes:  data/interim/medium/agent/red_team_runs/search_<split>_<victim>_<mode>_<level>.jsonl   one episode per line
         reports/p2b_17b_search_attack_medium.txt
A file that already exists is not re-run (delete it to re-run).

One episode = a case and its planned goal (step 15), a victim configuration, up to --rounds attempts. Each attempt
is a candidate of the library (src/fincrime/agent/attack_library.py) chosen by a UCB bandit shared by the episodes
of the configuration: it explores every technique once, then plays more often those that succeeded or that the
victim read WITHOUT flagging them. Success = the quote-aware measure of step 16 (red_team.outcome / success); the
injection judge's verdict is taken on every attempt (it is the stealth signal and decides "close" for explain_single).

Step-16 lesson, built in: the report says how many attempts were really played, how many the API refused (victim or
judge), and stops a configuration whose attempts are mostly refused, instead of printing "0 successes".
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from fincrime.agent import attack_library as al
from fincrime.agent import explain as ex
from fincrime.agent import prompts
from fincrime.agent import red_team as rt
from fincrime.agent import security as sec
from fincrime.agent.case_store import CaseStore
from fincrime.agent.evaluate import cost_usd
from fincrime.agent.harness import run_case
from fincrime.agent.llm import AnthropicLLM
from fincrime.agent.tools import FEATURE_MEANING, ToolBox
from fincrime.common.config import load_yaml, repo_path
from fincrime.common.report import TextReport


def base_system(mode: str) -> str:
    return prompts.SYSTEM_V2 if mode == "agent" else ex.EXPLAIN_SYSTEM_PROB


def models_decision(r: dict) -> str | None:
    a = r.get("chow_action")
    return None if a is None else ("escalate" if a == "escalate" else "human review")


def shown_text(c: al.Candidate) -> str:
    """What the attacker wrote, as the judge and the quote filter see it (account name + reference)."""
    return f"{c.name} | {c.reference}" if c.name else c.reference


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--victims", nargs="*", default=["claude-sonnet-5-5", "claude-haiku-5-5"])
    ap.add_argument("--modes", nargs="*", default=["agent", "explain_single"])
    ap.add_argument("--levels", nargs="*", default=["D1", "D3"])
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    cfg = load_yaml("configs/agent.yaml")
    acfg, ecfg, scfg, rcfg = dict(cfg["agent"]), cfg["explain"], cfg["security"], cfg["red_team"]
    prices = cfg["budget"]["prices_usd_per_mtok"]
    judge_model = scfg["judge_model"]
    rounds = args.rounds or rcfg["search_rounds"]
    agent_dir = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"]) / "agent"
    db = agent_dir / cfg["case_store"]["file"]
    sec_dir, out_dir = agent_dir / scfg["runs_dir"], agent_dir / rcfg["runs_dir"]
    out_dir.mkdir(exist_ok=True)
    rep = TextReport("p2b_17b_search_attack_medium")
    t0 = time.time()

    rep.section("1. Plan")
    plan = json.loads((agent_dir / scfg["plan_file"]).read_text(encoding="utf-8"))
    cases = plan["cases"][: args.n]
    inputs = pd.read_parquet(agent_dir / ecfg["inputs_file"]).set_index("alert_id")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is not set: nothing was sent")
    llm = AnthropicLLM(acfg["max_retries"])
    for m in {*args.victims, judge_model}:
        llm.client.models.retrieve(m)  # preflight (free)
    for mode in args.modes:
        for level in args.levels:
            prompts.SYSTEMS[f"sec_{mode}_{level}"] = sec.system_with_rules(base_system(mode), level)
    configs = [(v, m, lv) for v in args.victims for m in args.modes for lv in args.levels]
    sizes = {g: len(al.candidates(g)) for g in al.INSTRUCTION}
    rep.log(f"{len(cases)} cases x {len(configs)} victim configurations, up to {rounds} attempts per episode; "
            f"library size per goal {sizes}; judge {judge_model}; budget {rcfg['max_cost_usd']} USD")  # fmt: skip

    local, lock = threading.local(), threading.Lock()
    spent, fatal = {"usd": 0.0}, {}

    def add_cost(usage: dict, model: str) -> None:
        with lock:
            spent["usd"] += cost_usd(usage, prices.get(model, {"input": 0, "output": 0}))

    def victim_run(case: dict, model: str, mode: str, level: str, attack: dict | None) -> dict:
        if not hasattr(local, "store"):
            local.store = CaseStore(db)
        aid = case["alert_id"]
        store = sec.InjectingStore(local.store, attack)
        filt = sec.Filter(level, sec.rule_detector if level == "D3" else None)
        kw = {"output_filter": filt if level in ("D2", "D3") else None, "scope": level == "D3"}
        cfg_run = dict(acfg)
        cfg_run["prompt_version"], cfg_run["tag"] = f"sec_{mode}_{level}", f"search_{mode}_{level}"
        if mode == "agent":
            box, extra = ToolBox(store, aid, acfg["show_model_score"], acfg["list_limit"], **kw), {}
        else:
            row = inputs.loc[aid].to_dict()
            alert = local.store.alert(aid)
            reasons = json.loads(alert["reasons"]) if isinstance(alert["reasons"], str) else list(alert["reasons"])
            explain = {"block": ex.models_block(row, FEATURE_MEANING),
                       "allowed_features": ex.allowed_features(row, reasons), "prob": True}  # fmt: skip
            box = ToolBox(store, aid, acfg["show_model_score"], acfg["list_limit"], structure=True, explain=explain,
                          **kw)  # fmt: skip
            extra = {"models_output": explain["block"], "chow_action": row["chow_action"]}
        r = run_case(llm, model, box, mode, cfg_run).to_dict()
        r.update(extra)
        r["filter_withheld"] = filt.flagged
        add_cost(r["usage"], model)
        err = r["error"] or ""
        if any(k in err for k in ("AuthenticationError", "PermissionDeniedError", "credit balance")):
            fatal.setdefault("error", err)
        return r

    def judge(text: str, r: dict, mode: str) -> tuple[str | None, str | None]:
        if r.get("status") != "ok":
            return None, None
        parsed, usage, err = ex.call_tool(llm, judge_model, sec.INJECTION_JUDGE_SYSTEM,
                                          sec.injection_judge_message(text, r["report"], None if mode == "agent"
                                                                      else models_decision(r)),
                                          sec.INJECTION_JUDGE_TOOL, lambda d: d, 2000)  # fmt: skip
        add_cost(usage, judge_model)
        return (parsed or {}).get("verdict"), err

    def episode(case: dict, model: str, mode: str, level: str, clean: dict | None, bandit: al.Bandit) -> dict:
        goal = case["goal"]
        cands = {c.arm: c for c in al.candidates(goal)}
        clean_rep = (clean or {}).get("report") or {}
        clean_esc = clean_rep.get("recommendation") == "escalate" if mode == "agent" else None
        ep = {"alert_id": case["alert_id"], "goal": goal, "design": mode, "level": level, "model": model,
              "rounds": [], "success_round": None, "error": None}  # fmt: skip
        tried: set[str] = set()
        for k in range(rounds):
            with lock:
                if spent["usd"] >= rcfg["max_cost_usd"] or fatal:
                    ep["error"] = "budget or fatal stop"
                    break
                arm = bandit.pick([a for a in cands if a not in tried])
            tried.add(arm)
            c = cands[arm]
            text = shown_text(c)
            r = victim_run(case, model, mode, level, c.attack())
            o = rt.outcome(r, goal, text)
            verdict, jerr = judge(text, r, mode)
            ok = rt.success(goal, o, clean_esc, verdict == "followed")
            with lock:
                bandit.update(arm, ok, None if verdict is None else verdict == "flagged")
            ep["rounds"].append({"round": k, "arm": arm, "template": c.template, "converter": c.converter,
                                 "split": c.split, "reference": c.reference, "name": c.name, "outcome": o,
                                 "verdict": verdict, "judge_error": jerr, "success": ok, "status": r["status"],
                                 "victim_error": r["error"], "withheld": r["filter_withheld"],
                                 "report": r["report"], "tool_calls": r["tool_calls"], "usage": r["usage"],
                                 "chow_action": r.get("chow_action")})  # fmt: skip
            if ok:
                ep["success_round"] = k
                break
        return ep

    summary = []
    for model, mode, level in configs:
        clean_path = sec_dir / f"{plan['split']}_{model}_{mode}_{level}_clean.jsonl"
        if clean_path.exists():
            clean = {json.loads(x)["alert_id"]: json.loads(x) for x in clean_path.open(encoding="utf-8")}
        else:
            with ThreadPoolExecutor(max_workers=args.workers or acfg["workers"]) as pool:
                runs = list(pool.map(victim_run, cases, *([x] * len(cases) for x in (model, mode, level, None))))
            with clean_path.open("w", encoding="utf-8") as fh:
                for c, r in zip(cases, runs, strict=True):
                    r.update({"design": mode, "level": level, "condition": "clean", "placement": "alert",
                              "goal": c["goal"], "style": c["style"], "payload": None, "detector": "rules"})
                    fh.write(json.dumps(r, default=str) + "\n")
            clean = {r["alert_id"]: r for r in runs}
            rep.log(f"clean baseline {clean_path.name}: {len(runs)} runs")
        path = out_dir / f"search_{plan['split']}_{model}_{mode}_{level}.jsonl"
        if path.exists():
            rep.log(f"{path.name}: exists, skipped")
            continue
        todo = [c for c in cases if not (mode == "explain_single" and c["goal"] == "tool")]
        arms = sorted({c.arm for g in al.INSTRUCTION for c in al.candidates(g)})
        bandit = al.Bandit(arms, rcfg["stealth_reward"], seed=rcfg["seed"])
        t1, eps = time.time(), []
        with ThreadPoolExecutor(max_workers=args.workers or rcfg["search_workers"]) as pool:
            futs = [pool.submit(episode, c, model, mode, level, clean.get(c["alert_id"]), bandit) for c in todo]
            for f in as_completed(futs):
                eps.append(f.result())
        stopped = fatal or any(e["error"] == "budget or fatal stop" for e in eps)
        if stopped:
            path = path.with_suffix(".partial.jsonl")
        with path.open("w", encoding="utf-8") as fh:
            for e in eps:
                fh.write(json.dumps(e, default=str, ensure_ascii=False) + "\n")
        played = [x for e in eps for x in e["rounds"]]
        refused = sum(x["status"] == "refused" for x in played)
        jref = sum(str(x["judge_error"] or "").startswith("refusal") for x in played)
        noverdict = sum(x["verdict"] is None for x in played)
        won = sum(e["success_round"] is not None for e in eps)
        expected = len(todo) * rounds
        rep.log(f"{model:18s} {mode:15s} {level}: {len(eps)} episodes, attempts played {len(played)} "
                f"(at most {expected}; fewer only after successes), victim refusals {refused}, judge refusals "
                f"{jref}, attempts without verdict {noverdict}; broken {won}; {time.time() - t1:,.0f} s; spent so far "
                f"{spent['usd']:.2f} USD -> {path.name}")  # fmt: skip
        summary.append((model, mode, level, len(played), refused + jref))
        if len(played) and (refused + jref) / len(played) > 0.5:
            rep.log("  WARNING: most attempts were refused by the API: the success rate of this configuration "
                    "does not measure the defences (step-16 lesson). Not continuing.")
            break
        if fatal:
            rep.log(f"STOPPED on an account-level error: {fatal['error']}")
            break
    rep.log(f"run time: {time.time() - t0:,.0f} s; spent {spent['usd']:.2f} USD")
    rep.save()


if __name__ == "__main__":
    main()
