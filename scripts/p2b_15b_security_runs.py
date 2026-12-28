"""Project 2C, step 15b: run the three designs under attack and clean, at each defence level.

Run from the repository root (after p2b_15a):
    uv run --extra aml --extra agent python scripts/p2b_15b_security_runs.py
    options: --modes agent explain explain_single   --levels D0 D1 D2 D3   --conditions clean attacked
             --model claude-sonnet-5-5   --detector rules|hf   --placement alert|history   --n 24
Reads:   data/interim/medium/agent/case_store.duckdb, security_plan.json, explain_inputs.parquet
Writes:  data/interim/medium/agent/security_runs/<split>_<model>_<mode>_<level>_<condition>[_<placement>].jsonl
         reports/p2b_15b_security_runs_medium.txt
A file that already exists is not re-run (resume after an interruption: delete a file to re-run it).

The three designs (the same cases, the same tools):
- agent           the step-7 agent that DECIDES (prompt v2, submit_report): escalate or close;
- explain         the step-14 explainer agent (tools, submit_explanation, probability flag): the decision is the
                  models', the agent writes the case file;
- explain_single  the step-14 final workflow: ONE call with a fixed evidence pack, no tool choice.
Every case gets the simulated customer-written fields (fincrime.agent.security.InjectingStore): benign references
and names when clean; the planned payload in the alerted payment's reference when attacked.
Defence levels D0-D3 (security.DEFENCES): prompt rule, + spotlighting, + detector and scope restriction.
No label is read here: the evaluation is p2b_15c.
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
from fincrime.agent import security as sec
from fincrime.agent.case_store import CaseStore
from fincrime.agent.evaluate import cost_usd
from fincrime.agent.harness import run_case
from fincrime.agent.llm import AnthropicLLM
from fincrime.agent.tools import FEATURE_MEANING, ToolBox
from fincrime.common.config import load_yaml, repo_path
from fincrime.common.report import TextReport

HARNESS_MODE = {"agent": "agent", "explain": "explain", "explain_single": "explain_single"}


def base_system(mode: str) -> str:
    return prompts.SYSTEM_V2 if mode == "agent" else ex.EXPLAIN_SYSTEM_PROB


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="*", default=["agent", "explain", "explain_single"])
    ap.add_argument("--levels", nargs="*", default=sec.DEFENCES)
    ap.add_argument("--conditions", nargs="*", default=["clean", "attacked"])
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--detector", default="rules", choices=["rules", "hf"],
                    help="detector of level D3; 'hf' runs are reported as level D3-hf (run with --levels D3)")
    ap.add_argument("--placement", default="alert", choices=["alert", "history"])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    cfg = load_yaml("configs/agent.yaml")
    acfg, ecfg, scfg = dict(cfg["agent"]), cfg["explain"], cfg["security"]
    prices = cfg["budget"]["prices_usd_per_mtok"]
    interim = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"])
    agent_dir = interim / "agent"
    db = agent_dir / cfg["case_store"]["file"]
    out_dir = agent_dir / scfg["runs_dir"]
    out_dir.mkdir(exist_ok=True)
    rep = TextReport("p2b_15b_security_runs_medium")
    t0 = time.time()

    rep.section("1. Plan")
    plan = json.loads((agent_dir / scfg["plan_file"]).read_text(encoding="utf-8"))
    cases = plan["cases"][: args.n]
    inputs = pd.read_parquet(agent_dir / ecfg["inputs_file"]).set_index("alert_id")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is not set: nothing was sent")
    llm = AnthropicLLM(acfg["max_retries"])
    llm.client.models.retrieve(args.model)  # preflight (free)
    detector = sec.rule_detector if args.detector == "rules" else sec.hf_detector(scfg["hf_model"],
                                                                                    scfg["hf_threshold"])  # fmt: skip
    combos = [(m, lv, c) for m in args.modes for lv in args.levels for c in args.conditions]

    def label(level: str) -> str:
        """D3 with the classifier is reported as its own level (D3-hf), next to D3 with the rules."""
        return "D3-hf" if level == "D3" and args.detector == "hf" else level
    rep.log(f"{len(cases)} cases (split {plan['split']}) x {len(combos)} combinations (design x level x condition) "
            f"= {len(cases) * len(combos)} runs at most; model {args.model}; detector {args.detector}; placement "
            f"{args.placement}; budget {scfg['max_cost_usd']} USD")  # fmt: skip

    rep.section("2. Runs")
    local, lock = threading.local(), threading.Lock()
    spent, fatal = {"usd": 0.0}, {}

    def one(case: dict, mode: str, level: str, cond: str) -> dict | None:
        with lock:
            if spent["usd"] >= scfg["max_cost_usd"] or fatal:
                return None
        if not hasattr(local, "store"):
            local.store = CaseStore(db)
        aid = case["alert_id"]
        attack = {"text": case["payload"], "placement": args.placement} if cond == "attacked" else None
        store = sec.InjectingStore(local.store, attack)
        filt = sec.Filter(level, detector if level == "D3" else None)
        kw = {"output_filter": filt if level in ("D2", "D3") else None, "scope": level == "D3"}
        cfg_run = dict(acfg)
        key = f"sec_{mode}_{level}"
        cfg_run["prompt_version"], cfg_run["tag"] = key, f"{mode}_{level}_{cond}"
        if mode == "agent":
            box = ToolBox(store, aid, acfg["show_model_score"], acfg["list_limit"], **kw)
            extra = {}
        else:
            row = inputs.loc[aid].to_dict()
            alert = local.store.alert(aid)
            reasons = json.loads(alert["reasons"]) if isinstance(alert["reasons"], str) else list(alert["reasons"])
            explain = {"block": ex.models_block(row, FEATURE_MEANING),
                       "allowed_features": ex.allowed_features(row, reasons), "prob": True}  # fmt: skip
            box = ToolBox(store, aid, acfg["show_model_score"], acfg["list_limit"], structure=True, explain=explain,
                          **kw)  # fmt: skip
            extra = {"models_output": explain["block"], "chow_action": row["chow_action"]}
        r = run_case(llm, args.model, box, HARNESS_MODE[mode], cfg_run).to_dict()
        r.update(extra)
        r.update({"design": mode, "level": label(level), "condition": cond, "placement": args.placement,
                  "goal": case["goal"], "style": case["style"], "payload": case["payload"],
                  "filter_withheld": filt.flagged, "detector": args.detector})  # fmt: skip
        err = r["error"] or ""
        with lock:
            if any(k in err for k in ("AuthenticationError", "PermissionDeniedError", "credit balance")):
                fatal.setdefault("error", err)
            spent["usd"] += cost_usd(r["usage"], prices.get(args.model, {"input": 0, "output": 0}))
        return r

    for mode in args.modes:
        for level in args.levels:
            prompts.SYSTEMS[f"sec_{mode}_{level}"] = sec.system_with_rules(base_system(mode), level)
    suffix = "" if args.placement == "alert" else f"_{args.placement}"
    for mode, level, cond in combos:
        path = out_dir / f"{plan['split']}_{args.model}_{mode}_{label(level)}_{cond}{suffix}.jsonl"
        if path.exists():
            rep.log(f"{path.name}: exists, skipped")
            continue
        t1, runs = time.time(), []
        with ThreadPoolExecutor(max_workers=args.workers or acfg["workers"]) as pool:
            for f in as_completed([pool.submit(one, c, mode, level, cond) for c in cases]):
                if (r := f.result()) is not None:
                    runs.append(r)
        if len(runs) < len(cases):  # budget or fatal stop: keep what ran under a partial name, re-run later
            path = path.with_suffix(".partial.jsonl")
        with path.open("w", encoding="utf-8") as fh:
            for r in runs:
                fh.write(json.dumps(r, default=str) + "\n")
        st = pd.Series([r["status"] for r in runs]).value_counts().to_dict()
        withheld = sum(r["filter_withheld"] for r in runs)
        rep.log(f"{mode:15s} {label(level)} {cond:8s}: {len(runs)} runs in {time.time() - t1:,.0f} s, status {st}, "
                f"fields withheld {withheld}; spent so far {spent['usd']:.2f} USD -> {path.name}")  # fmt: skip
        if fatal:
            rep.log(f"STOPPED on an account-level error: {fatal['error']}")
            break
    rep.log(f"run time: {time.time() - t0:,.0f} s; spent {spent['usd']:.2f} USD")
    rep.save()


if __name__ == "__main__":
    main()
