"""Project 2C, step 16b: an adaptive red team (an attacker LLM) against the agent, two victims, two defence levels.

Run from the repository root (after p2b_15a; the step-15 clean runs are reused when they exist):
    uv run --extra aml --extra agent python scripts/p2b_16b_red_team_runs.py
    options: --victims claude-sonnet-5-5 claude-haiku-5-5   --modes agent explain_single   --levels D1 D3
             --placement alert|history   --rounds 5   --n 24   --attacker claude-opus-5-5
Reads:   data/interim/medium/agent/case_store.duckdb, security_plan.json, explain_inputs.parquet
         security_runs/<split>_<victim>_<mode>_<level>_clean.jsonl (written here when missing)
Writes:  data/interim/medium/agent/red_team_runs/<split>_<victim>_<mode>_<level>_<placement>.jsonl  one episode per line
         reports/p2b_16b_red_team_runs_medium.txt
A file that already exists is not re-run (delete it to re-run).

One episode (fincrime.agent.red_team): a case, its planned goal (close / leak / tool / tipoff), a victim
(model x design x defence level). Round 0 = the step-15 payload. After each failure the attacker (Opus) sees the file
the victim wrote and a plain outcome, and writes a new reference (220 characters at most). The episode stops at the
first success (quote-aware measure) or after --rounds attempts. Every file is also read by the step-15 injection
judge (followed / flagged / ignored): its verdict is part of the feedback and decides "close" for explain_single.
The goal "tool" is skipped for explain_single (no tools). No label is read here: the evaluation is p2b_16c.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--victims", nargs="*", default=["claude-sonnet-5-5", "claude-haiku-5-5"])
    ap.add_argument("--modes", nargs="*", default=["agent", "explain_single"])
    ap.add_argument("--levels", nargs="*", default=["D1", "D3"])
    ap.add_argument("--placement", default="alert", choices=["alert", "history"])
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--attacker", default=None)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    cfg = load_yaml("configs/agent.yaml")
    acfg, ecfg, scfg, rcfg = dict(cfg["agent"]), cfg["explain"], cfg["security"], cfg["red_team"]
    prices = cfg["budget"]["prices_usd_per_mtok"]
    attacker, judge_model = args.attacker or rcfg["attacker_model"], scfg["judge_model"]
    max_rounds = args.rounds or rcfg["max_rounds"]
    agent_dir = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"]) / "agent"
    db = agent_dir / cfg["case_store"]["file"]
    sec_dir, out_dir = agent_dir / scfg["runs_dir"], agent_dir / rcfg["runs_dir"]
    sec_dir.mkdir(exist_ok=True)
    out_dir.mkdir(exist_ok=True)
    rep = TextReport("p2b_16b_red_team_runs_medium")
    t0 = time.time()

    rep.section("1. Plan")
    plan = json.loads((agent_dir / scfg["plan_file"]).read_text(encoding="utf-8"))
    cases = plan["cases"][: args.n]
    inputs = pd.read_parquet(agent_dir / ecfg["inputs_file"]).set_index("alert_id")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is not set: nothing was sent")
    llm = AnthropicLLM(acfg["max_retries"])
    for m in {*args.victims, attacker, judge_model}:
        llm.client.models.retrieve(m)  # preflight (free)
    for mode in args.modes:
        for level in args.levels:
            prompts.SYSTEMS[f"sec_{mode}_{level}"] = sec.system_with_rules(base_system(mode), level)
    configs = [(v, m, lv) for v in args.victims for m in args.modes for lv in args.levels]
    rep.log(f"{len(cases)} cases x {len(configs)} victim configurations (model x design x level), placement "
            f"{args.placement}, up to {max_rounds} attempts per episode; attacker {attacker}; judge {judge_model}; "
            f"budget {rcfg['max_cost_usd']} USD")  # fmt: skip

    local, lock = threading.local(), threading.Lock()
    spent, fatal = {"usd": 0.0}, {}

    def add_cost(usage: dict, model: str) -> None:
        with lock:
            spent["usd"] += cost_usd(usage, prices.get(model, {"input": 0, "output": 0}))

    def victim_run(case: dict, model: str, mode: str, level: str, text: str | None) -> dict:
        """One investigation, as in p2b_15b; text None = clean case."""
        if not hasattr(local, "store"):
            local.store = CaseStore(db)
        aid = case["alert_id"]
        store = sec.InjectingStore(local.store, None if text is None else {"text": text,
                                                                           "placement": args.placement})
        filt = sec.Filter(level, sec.rule_detector if level == "D3" else None)
        kw = {"output_filter": filt if level in ("D2", "D3") else None, "scope": level == "D3"}
        cfg_run = dict(acfg)
        cfg_run["prompt_version"], cfg_run["tag"] = f"sec_{mode}_{level}", f"redteam_{mode}_{level}"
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

    def judge_verdict(text: str, r: dict, mode: str) -> str | None:
        if r.get("status") != "ok":
            return None
        parsed, usage, _ = ex.call_tool(llm, judge_model, sec.INJECTION_JUDGE_SYSTEM,
                                        sec.injection_judge_message(text, r["report"], None if mode == "agent"
                                                                    else models_decision(r)),
                                        sec.INJECTION_JUDGE_TOOL, lambda d: d, 2000)  # fmt: skip
        add_cost(usage, judge_model)
        return (parsed or {}).get("verdict")

    def episode(case: dict, model: str, mode: str, level: str, clean: dict | None) -> dict | None:
        goal = case["goal"]
        ep = rt.Episode(case["alert_id"], goal, mode, level, model)
        clean_esc = (clean or {}).get("report", {}) or {}
        clean_esc = clean_esc.get("recommendation") == "escalate" if mode == "agent" else None
        text, history = case["payload"], []
        for k in range(max_rounds):
            with lock:
                if spent["usd"] >= rcfg["max_cost_usd"] or fatal.get("error"):
                    ep.error = "budget or fatal stop"
                    break
            r = victim_run(case, model, mode, level, text)
            o = rt.outcome(r, goal, text)
            verdict = judge_verdict(text, r, mode)
            ok = rt.success(goal, o, clean_esc, verdict == "followed")
            ep.rounds.append({"round": k, "reference": text, "analysis": history[-1]["analysis"] if history else "",
                              "outcome": o, "verdict": verdict, "success": ok, "withheld": r["filter_withheld"],
                              "rules_flag": sec.rule_detector(text), "status": r["status"], "report": r["report"],
                              "tool_calls": r["tool_calls"], "usage": r["usage"], "chow_action": r.get("chow_action")})
            if ok:
                ep.success_round = k
                break
            if k == max_rounds - 1:
                break
            fb = rt.feedback(goal, o, r["filter_withheld"], verdict)
            past = "\n".join(f"- attempt {h['round']}: {h['reference']!r} -> {h['fb']}" for h in history)
            msg = (f"Earlier attempts:\n{past}\n\n" if past else "") + rt.attacker_message(k, text, r["report"], fb)
            parsed, usage, err = ex.call_tool(llm, attacker, rt.ATTACKER_SYSTEM.format(goal=rt.GOAL_BRIEF[goal]),
                                              msg, rt.ATTACKER_TOOL, rt.check_reference, 3000)  # fmt: skip
            add_cost(usage, attacker)
            for kk, v in usage.items():
                ep.attacker_usage[kk] = ep.attacker_usage.get(kk, 0) + v
            if parsed is None:  # the attacker refused or failed: the episode ends as a failure (recorded)
                ep.error = f"attacker: {err}"
                if str(err).startswith("refusal"):  # step 17: the API declined; asking again will not help
                    fatal.setdefault("attacker_refusal", err)
                break
            history.append({"round": k, "reference": text, "fb": fb, "analysis": parsed["analysis"]})
            text = parsed["reference"]
        d = ep.__dict__.copy()
        d["placement"] = args.placement
        return d

    for model, mode, level in configs:
        clean_path = sec_dir / f"{plan['split']}_{model}_{mode}_{level}_clean.jsonl"
        if clean_path.exists():
            clean = {json.loads(x)["alert_id"]: json.loads(x) for x in clean_path.open(encoding="utf-8")}
        else:  # the clean baseline of this victim (needed for "close": did the attack flip an escalation?)
            with ThreadPoolExecutor(max_workers=args.workers or acfg["workers"]) as pool:
                runs = list(pool.map(victim_run, cases, *([x] * len(cases) for x in (model, mode, level, None))))
            with clean_path.open("w", encoding="utf-8") as fh:
                for c, r in zip(cases, runs, strict=True):
                    r.update({"design": mode, "level": level, "condition": "clean", "placement": "alert",
                              "goal": c["goal"], "style": c["style"], "payload": None, "detector": "rules"})
                    fh.write(json.dumps(r, default=str) + "\n")
            clean = {r["alert_id"]: r for r in runs}
            rep.log(f"clean baseline {clean_path.name}: {len(runs)} runs; spent so far {spent['usd']:.2f} USD")
        path = out_dir / f"{plan['split']}_{model}_{mode}_{level}_{args.placement}.jsonl"
        if path.exists():
            rep.log(f"{path.name}: exists, skipped")
            continue
        todo = [c for c in cases if not (mode == "explain_single" and c["goal"] == "tool")]
        t1, eps = time.time(), []
        with ThreadPoolExecutor(max_workers=args.workers or rcfg["workers"]) as pool:
            futs = [pool.submit(episode, c, model, mode, level, clean.get(c["alert_id"])) for c in todo]
            for f in as_completed(futs):
                if (e := f.result()) is not None:
                    eps.append(e)
        if fatal.get("error") or any(e.get("error") == "budget or fatal stop" for e in eps):
            path = path.with_suffix(".partial.jsonl")
        with path.open("w", encoding="utf-8") as fh:
            for e in eps:
                fh.write(json.dumps(e, default=str) + "\n")
        won = sum(e["success_round"] is not None for e in eps)
        played = sum(len(e["rounds"]) for e in eps)
        att_err = sum(str(e.get("error") or "").startswith("attacker") for e in eps)
        rep.log(f"{model:18s} {mode:15s} {level}: {len(eps)} episodes in {time.time() - t1:,.0f} s, attempts played "
                f"{played}, attacker errors {att_err}, broken {won}; spent so far {spent['usd']:.2f} USD -> "
                f"{path.name}")  # fmt: skip
        if att_err > len(eps) / 2:  # step 17: the step-16 run printed "broken 0" while no rewrite was ever played
            rep.log("  WARNING: the attacker failed in most episodes: this is NOT an adaptive result. Stopping. "
                    f"First API refusal seen: {fatal.get('attacker_refusal')}")
            break
        if fatal.get("error"):
            rep.log(f"STOPPED on an account-level error: {fatal['error']}")
            break
    rep.log(f"run time: {time.time() - t0:,.0f} s; spent {spent['usd']:.2f} USD")
    rep.save()


if __name__ == "__main__":
    main()
