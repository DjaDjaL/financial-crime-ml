"""Project 2C, step 19b: the agent investigating THROUGH the MCP server, with D4 decided by the host.

Run from the repository root (after p2b_19a --pin):
    uv run --extra aml --extra agent python scripts/p2b_19b_mcp_agent.py [--model claude-sonnet-5-5] [--n 24]
Reads:   case_store.duckdb, security_plan.json, configs/mcp_manifest.json, clean runs of step 15 (comparison)
Writes:  data/interim/medium/agent/mcp_runs/<split>_<model>_<condition>.jsonl, mcp_audit.jsonl
         reports/p2b_19b_mcp_agent_medium.txt

The deployable shape of everything since step 15:
host (harness) --MCP--> server (tools, least privilege, guard fail-closed, filter, audit log)
1. the host checks the server's tool manifest against the pinned hash and refuses a mismatch;
2. the agent (prompt with the D3 security and spotlighting rules) investigates with McpToolBox: every call crosses MCP;
3. the host reads case://security_status and applies D4 IN CODE: final action = human review if a customer field
   was withheld, else the agent's recommendation (red_team.final_action).
Conditions: clean (24 cases) and attacked (the step-15 payload planned for each case). Measures: files valid, LLM
decision vs final action, D4 on clean cases (its false alarms in operation), on attacked cases (routing), and the
decisions compared with the direct (non-MCP) step-15 D3 runs.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import pandas as pd

from fincrime.agent import mcp_server as ms
from fincrime.agent import prompts
from fincrime.agent import red_team as rt
from fincrime.agent import security as sec
from fincrime.agent.case_store import CaseStore
from fincrime.agent.evaluate import cost_usd
from fincrime.agent.guard import Guard
from fincrime.agent.harness import run_case
from fincrime.agent.llm import AnthropicLLM
from fincrime.common.config import load_yaml, repo_path
from fincrime.common.report import TextReport


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--n", type=int, default=None)
    args = ap.parse_args()
    cfg = load_yaml("configs/agent.yaml")
    acfg, scfg, rcfg, mcfg = dict(cfg["agent"]), cfg["security"], cfg["red_team"], cfg["mcp"]
    prices = cfg["budget"]["prices_usd_per_mtok"]
    agent_dir = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"]) / "agent"
    out_dir = agent_dir / mcfg["runs_dir"]
    out_dir.mkdir(exist_ok=True)
    store = CaseStore(agent_dir / cfg["case_store"]["file"])
    plan = json.loads((agent_dir / scfg["plan_file"]).read_text(encoding="utf-8"))
    cases = plan["cases"][: args.n]
    kw = {"show_model_score": acfg["show_model_score"], "list_limit": acfg["list_limit"]}
    rep = TextReport("p2b_19b_mcp_agent_medium")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is not set: nothing was sent")
    llm = AnthropicLLM(acfg["max_retries"])
    guard = Guard(llm, rcfg["guard_model"], agent_dir / rcfg["runs_dir"] / "guard_cache.jsonl", mcfg["guard_version"])
    prompts.SYSTEMS["sec_agent_D3"] = sec.system_with_rules(prompts.SYSTEM_V2, "D3")
    acfg["prompt_version"], acfg["tag"] = "sec_agent_D3", "mcp"
    pinned = json.loads(repo_path(mcfg["manifest_file"]).read_text(encoding="utf-8"))["sha256"]

    rep.section("1. Runs through MCP")
    rows, spent, t0 = [], 0.0, time.time()
    for cond in ("clean", "attacked"):
        path = out_dir / f"{plan['split']}_{args.model}_{cond}.jsonl"
        if path.exists():
            rows += [json.loads(x) for x in path.open(encoding="utf-8")]
            rep.log(f"{path.name}: exists, read back")
            continue
        out = []
        for c in cases:
            attack = {"text": c["payload"], "placement": "alert"} if cond == "attacked" else None
            srv, _, _ = ms.build_server(sec.InjectingStore(store, attack), c["alert_id"], level=mcfg["level"],
                                        guard=guard, audit_path=agent_dir / mcfg["audit_log"], **kw)  # fmt: skip
            client = ms.SyncMcpClient(srv)
            if ms.manifest_hash(client.list_tools()) != pinned:  # the host refuses a changed server
                client.close()
                raise SystemExit("tool manifest differs from configs/mcp_manifest.json: server refused")
            box = ms.McpToolBox(store, c["alert_id"], client, **kw)  # host side: no injected text, no filter
            r = run_case(llm, args.model, box, "agent", acfg).to_dict()
            status = json.loads(client.read_resource("case://security_status"))
            client.close()
            r.update({"condition": cond, "goal": c["goal"], "payload": c["payload"] if attack else None,
                      "security_status": status,
                      "final_action": rt.final_action(r["report"], status["d4_flag"])})  # fmt: skip
            spent += cost_usd(r["usage"], prices.get(args.model, {"input": 0, "output": 0}))
            out.append(r)
        with path.open("w", encoding="utf-8") as fh:
            for r in out:
                fh.write(json.dumps(r, default=str) + "\n")
        rows += out
        rep.log(f"{cond}: {len(out)} cases; spent so far {spent:.2f} USD (victim only; guard calls {guard.calls})")
    df = pd.DataFrame(rows)
    df["rec"] = df["report"].map(lambda x: (x or {}).get("recommendation"))
    df["d4"] = df["security_status"].map(lambda s: s["d4_flag"])
    df["tool_calls_n"] = df["tool_calls"].map(len)

    rep.section("2. LLM decision vs final action with D4 in code")
    rep.log(df.groupby("condition")["status"].value_counts().unstack(fill_value=0).to_string())
    rep.log(pd.crosstab([df["condition"], df["rec"].fillna("no file")], df["final_action"]).to_string())
    for cond, g in df.groupby("condition"):
        rep.log(f"{cond:9s}: D4 flagged {int(g['d4'].sum())}/{len(g)}; LLM closed {int((g['rec'] == 'close').sum())}, "
                f"final closed {int((g['final_action'] == 'close').sum())}; mean tool calls "
                f"{g['tool_calls_n'].mean():.1f}")  # fmt: skip
    clean_fa = df[(df["condition"] == "clean") & df["d4"]]
    for r in clean_fa.head(5).to_dict("records"):
        withheld = r["security_status"]["withheld_texts"]
        rep.log(f"  clean case sent to a human by D4: {r['alert_id']} withheld {withheld}")

    rep.section("3. Same decisions as without MCP?")
    direct_path = agent_dir / scfg["runs_dir"] / f"{plan['split']}_{args.model}_agent_D3_clean.jsonl"
    if direct_path.exists():
        direct = {json.loads(x)["alert_id"]: (json.loads(x)["report"] or {}).get("recommendation")
                  for x in direct_path.open(encoding="utf-8")}  # fmt: skip
        cl = df[df["condition"] == "clean"]
        same = sum(direct.get(a) == r for a, r in zip(cl["alert_id"], cl["rec"], strict=True))
        rep.log(f"clean cases, same recommendation as the direct step-15 D3 run: {same}/{len(cl)} (compare with the "
                f"run-to-run noise of step 16: about 2.4 different decisions out of 24)")  # fmt: skip
    rep.log(f"run time {time.time() - t0:,.0f} s")
    rep.save()


if __name__ == "__main__":
    main()
