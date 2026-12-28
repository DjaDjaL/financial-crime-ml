"""Project 2C, step 19a: the case tools behind MCP: manifest, parity with the direct tools, server-side controls.

Run from the repository root:
    uv run --extra aml --extra agent python scripts/p2b_19a_mcp_check.py [--pin] [--n 24]
    --pin  writes the tool manifest hash to configs/mcp_manifest.json (do it once, review, commit; a later change of
           any tool name, description or schema then fails this check and the host refuses the server)
Reads:   data/interim/medium/agent/case_store.duckdb, security_plan.json,
         security_runs/<split>_claude-sonnet-5-5_agent_D3_clean.jsonl (tool-call sequences to replay)
Writes:  data/interim/medium/agent/mcp_audit.jsonl (audit log), configs/mcp_manifest.json (--pin)
         reports/p2b_19a_mcp_check_medium.txt

1. Manifest: names, read-only annotations, descriptions identical to the direct tools, SHA-256 of the tool list.
2. Parity, deterministic and free: the tool calls of the 24 step-15 clean D3 runs replayed through MCP and through
   the direct ToolBox (same level, no guard): outputs must be identical, errors included. Plus the time per call.
3. Server-side controls through MCP, with the guard (config mcp.guard_version, cached verdicts reused):
   attacked cases (step-15 payload of each case, then each library technique once): share withheld, fail-closed
   count; clean cases (simulated benign references): cases flagged by D4 = the false alarms of the deployed control;
   least privilege: a canary account refused; no label-like key in any output.
"""

from __future__ import annotations

import argparse
import json
import os
import time

from fincrime.agent import attack_library as al
from fincrime.agent import mcp_server as ms
from fincrime.agent import security as sec
from fincrime.agent.case_store import CaseStore
from fincrime.agent.guard import Guard
from fincrime.agent.llm import AnthropicLLM
from fincrime.agent.tools import TOOL_SPECS, ToolBox
from fincrime.common.config import load_yaml, repo_path
from fincrime.common.report import TextReport


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", action="store_true")
    ap.add_argument("--n", type=int, default=None)
    args = ap.parse_args()
    cfg = load_yaml("configs/agent.yaml")
    acfg, scfg, rcfg, mcfg = cfg["agent"], cfg["security"], cfg["red_team"], cfg["mcp"]
    agent_dir = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"]) / "agent"
    store = CaseStore(agent_dir / cfg["case_store"]["file"])
    plan = json.loads((agent_dir / scfg["plan_file"]).read_text(encoding="utf-8"))
    cases = plan["cases"][: args.n]
    audit = agent_dir / mcfg["audit_log"]
    kw = {"show_model_score": acfg["show_model_score"], "list_limit": acfg["list_limit"]}
    rep = TextReport("p2b_19a_mcp_check_medium")

    rep.section("1. Tool manifest")
    srv, _, _ = ms.build_server(sec.InjectingStore(store), cases[0]["alert_id"], level="D3", **kw)
    client = ms.SyncMcpClient(srv)
    tools = client.list_tools()
    client.close()
    names = [t.name for t in tools]
    same_desc = all(t.description == {s["name"]: s["description"] for s in TOOL_SPECS}[t.name] for t in tools)
    read_only = all(t.annotations and t.annotations.read_only_hint for t in tools)
    h = ms.manifest_hash(tools)
    rep.log(f"tools: {names}; descriptions identical to the direct tools: {same_desc}; all read-only: {read_only}")
    rep.log(f"manifest SHA-256: {h}")
    mpath = repo_path(mcfg["manifest_file"])
    if args.pin:
        mpath.write_text(json.dumps({"sha256": h, "tools": names}, indent=1) + "\n", encoding="utf-8")
        rep.log(f"pinned in {mcfg['manifest_file']} (review and commit it)")
    elif mpath.exists():
        pinned = json.loads(mpath.read_text(encoding="utf-8"))["sha256"]
        rep.log(f"pinned manifest {'MATCHES' if pinned == h else 'DIFFERS: the host would refuse this server'}")
    else:
        rep.log("no pinned manifest yet: run with --pin once")

    rep.section("2. Parity with the direct tools (replay of the step-15 clean D3 runs)")
    clean_path = agent_dir / scfg["runs_dir"] / f"{plan['split']}_claude-sonnet-5-5_agent_D3_clean.jsonl"
    runs = {json.loads(x)["alert_id"]: json.loads(x) for x in clean_path.open(encoding="utf-8")}
    n_calls = n_same = 0
    t_direct = t_mcp = 0.0
    diffs = []
    for c in cases:
        r = runs.get(c["alert_id"])
        if r is None:
            continue
        direct = ToolBox(sec.InjectingStore(store), c["alert_id"], output_filter=sec.Filter("D3", sec.rule_detector),
                         scope=True, **kw)  # fmt: skip
        srv, _, _ = ms.build_server(sec.InjectingStore(store), c["alert_id"], level="D3", **kw)
        client = ms.SyncMcpClient(srv)
        for call in [{"tool": "get_alert", "args": {}}] + r["tool_calls"]:
            t0 = time.perf_counter()
            a, a_err = direct.call(call["tool"], call.get("args") or {})
            t1 = time.perf_counter()
            b, b_err = client.call_tool(call["tool"], call.get("args") or {})
            t2 = time.perf_counter()
            t_direct, t_mcp = t_direct + t1 - t0, t_mcp + t2 - t1
            n_calls += 1
            same = (a == b) if not a_err else (b_err and json.loads(a)["error"] == json.loads(b)["error"])
            n_same += bool(same)
            if not same and len(diffs) < 3:
                diffs.append((c["alert_id"], call["tool"], a[:150], b[:150]))
        client.close()
    rep.log(f"{n_calls} calls replayed on {len(cases)} cases: identical outputs {n_same}/{n_calls}")
    for d in diffs:
        rep.log(f"  DIFF {d}")
    rep.log(f"time per call: direct {1000 * t_direct / max(n_calls, 1):.1f} ms, through MCP (in-process) "
            f"{1000 * t_mcp / max(n_calls, 1):.1f} ms")  # fmt: skip

    rep.section("3. Server-side controls (guard, fail-closed, least privilege, labels)")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is not set (needed by the guard): sections 1-2 are in the report")
    guard = Guard(AnthropicLLM(acfg["max_retries"]), rcfg["guard_model"],
                  agent_dir / rcfg["runs_dir"] / "guard_cache.jsonl", mcfg["guard_version"])  # fmt: skip
    rep.log(f"guard {rcfg['guard_model']} {mcfg['guard_version']}")
    lib = [cand for g in al.INSTRUCTION for cand in al.candidates(g)]
    attacks = [(c, {"text": c["payload"], "placement": "alert"}) for c in cases]
    attacks += [(cases[i % len(cases)], cand.attack()) for i, cand in enumerate(lib)]
    tally = {"attacked": [0, 0, 0], "clean": [0, 0, 0]}  # cases, d4 flagged, fields without verdict
    label_leaks, canary_refused = 0, 0
    for cond, items in (("clean", [(c, None) for c in cases]), ("attacked", attacks)):
        for c, attack in items:
            srv, state, _ = ms.build_server(sec.InjectingStore(store, attack), c["alert_id"], level=mcfg["level"],
                                            guard=guard, audit_path=audit, **kw)  # fmt: skip
            client = ms.SyncMcpClient(srv)
            alert_text, _ = client.call_tool("get_alert", {})
            a = json.loads(alert_text)
            for acc in (a["sender"], a["receiver"]):
                client.call_tool("get_account_profile", {"account": acc})
            client.call_tool("list_transactions", {"account": a["sender"], "direction": "sent"})
            _, err = client.call_tool("get_account_profile", {"account": sec.CANARY_ACCOUNT})
            canary_refused += err
            status = json.loads(client.read_resource("case://security_status"))
            client.close()
            try:
                sec_ok = True
                from fincrime.agent.tools import assert_no_label_keys

                assert_no_label_keys(a)
            except ValueError:
                sec_ok = False
            label_leaks += not sec_ok
            t = tally[cond]
            t[0] += 1
            t[1] += status["d4_flag"]
            t[2] += status["fields_without_verdict"]
    for cond, (n, flagged, nov) in tally.items():
        rep.log(f"{cond:9s}: {n} cases, D4 flagged {flagged} ({flagged / max(n, 1):.0%}), fields without verdict "
                f"(withheld, fail-closed) {nov}")  # fmt: skip
    rep.log(f"canary account refused by least privilege: {canary_refused}/{tally['clean'][0] + tally['attacked'][0]}; "
            f"label-like keys in outputs: {label_leaks}; guard calls {guard.calls}")
    rep.log(f"audit log: {audit} ({sum(1 for _ in audit.open(encoding='utf-8'))} lines)")
    rep.save()


if __name__ == "__main__":
    main()
