"""Project 2C, step 20a: are the case tools deterministic? (the 25 differences of the step-19 parity check)

Run from the repository root (no API call):
    uv run --extra aml --extra agent python scripts/p2b_20a_determinism.py [--n 24] [--repeats 3]
Reads:   case_store.duckdb, security_plan.json, security_runs/<split>_claude-sonnet-5-5_agent_D3_clean.jsonl
Writes:  reports/p2b_20a_determinism_medium.txt

Step 19 replayed 186 tool calls through MCP and directly: 161 identical, 25 not, with the same first 150 characters.
Two explanations: MCP changes something, or the tools themselves do not return the same thing twice. To separate
them, the same call sequences are replayed:
  A. direct vs direct, with the step-19 SQL (CaseStore(legacy_order=True));
  B. direct vs direct, with the step-20 SQL (complete tie-breaks in every ORDER BY ... LIMIT);
  C. direct vs MCP, with the step-20 SQL.
If A differs and B, C do not, the cause was the database's order of tied rows, not MCP. For each difference the
report gives the JSON path of the first differing value (e.g. sent.payment_formats[0].payment_format).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from typing import Any

from fincrime.agent import mcp_server as ms
from fincrime.agent import security as sec
from fincrime.agent.case_store import CaseStore
from fincrime.agent.tools import ToolBox
from fincrime.common.config import load_yaml, repo_path
from fincrime.common.report import TextReport


def first_diff(a: Any, b: Any, path: str = "") -> str | None:
    """JSON path of the first value that differs, or None."""
    if type(a) is not type(b):
        return path or "(root)"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f"{path}.{k}".lstrip(".")
            if (d := first_diff(a[k], b[k], f"{path}.{k}")) is not None:
                return d.lstrip(".")
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}(length)"
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            if (d := first_diff(x, y, f"{path}[{i}]")) is not None:
                return d
        return None
    return None if a == b else (path or "(root)")


def generic(path: str) -> str:
    """sent.payment_formats[0].n -> sent.payment_formats[].n (to count by field)."""
    import re

    return re.sub(r"\[\d+\]", "[]", path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=3, help="passes per comparison (ties are random: repeat)")
    args = ap.parse_args()
    cfg = load_yaml("configs/agent.yaml")
    acfg, scfg = cfg["agent"], cfg["security"]
    agent_dir = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"]) / "agent"
    db = agent_dir / cfg["case_store"]["file"]
    plan = json.loads((agent_dir / scfg["plan_file"]).read_text(encoding="utf-8"))
    clean_path = agent_dir / scfg["runs_dir"] / f"{plan['split']}_claude-sonnet-5-5_agent_D3_clean.jsonl"
    runs = {json.loads(x)["alert_id"]: json.loads(x) for x in clean_path.open(encoding="utf-8")}
    cases = [c for c in plan["cases"][: args.n] if c["alert_id"] in runs]
    kw = {"show_model_score": acfg["show_model_score"], "list_limit": acfg["list_limit"]}
    rep = TextReport("p2b_20a_determinism_medium")

    def direct(store: CaseStore, aid: str) -> ToolBox:
        return ToolBox(sec.InjectingStore(store), aid, output_filter=sec.Filter("D3", sec.rule_detector), scope=True,
                       **kw)  # fmt: skip

    stores = {"legacy": (CaseStore(db, legacy_order=True), CaseStore(db, legacy_order=True)),
              "fixed": (CaseStore(db), CaseStore(db))}  # fmt: skip
    results = {}
    for label, mode, via_mcp in (("A. direct vs direct, step-19 SQL", "legacy", False),
                                 ("B. direct vs direct, step-20 SQL", "fixed", False),
                                 ("C. direct vs MCP, step-20 SQL", "fixed", True)):  # fmt: skip
        s1, s2 = stores[mode]
        n = same = 0
        paths: Counter = Counter()
        tools: Counter = Counter()
        for _ in range(args.repeats):
            for c in cases:
                aid = c["alert_id"]
                box1 = direct(s1, aid)
                if via_mcp:
                    srv, _, _ = ms.build_server(sec.InjectingStore(s2), aid, level="D3", **kw)
                    client = ms.SyncMcpClient(srv)
                    call2 = client.call_tool
                else:
                    client, call2 = None, direct(s2, aid).call
                for call in [{"tool": "get_alert", "args": {}}] + runs[aid]["tool_calls"]:
                    a, _ = box1.call(call["tool"], call.get("args") or {})
                    b, _ = call2(call["tool"], call.get("args") or {})
                    n += 1
                    if a == b:
                        same += 1
                        continue
                    tools[call["tool"]] += 1
                    paths[generic(first_diff(json.loads(a), json.loads(b)) or "(text only)")] += 1
                if client is not None:
                    client.close()
        results[label] = (same, n)
        rep.section(label)
        rep.log(f"identical outputs {same}/{n} over {args.repeats} passes of {len(cases)} cases")
        if paths:
            rep.log(f"differences by tool: {dict(tools)}")
            rep.log("first differing field (generic path), most frequent:")
            for p, k in paths.most_common(8):
                rep.log(f"  {k:4d}  {p}")
    rep.section("Conclusion")
    a, b, c = (results[k] for k in results)
    if a[0] < a[1] and b[0] == b[1] and c[0] == c[1]:
        rep.log("The differences come from the store's order of tied rows (A differs, B and C do not): MCP returns "
                "exactly what the tools return. Fixed by complete tie-breaks.")
    elif b[0] < b[1]:
        rep.log("Direct vs direct still differs with the step-20 SQL: another source of non-determinism remains "
                "(e.g. floating-point sums computed in parallel): see the fields above.")
    else:
        rep.log("See the counts above.")
    rep.save()


if __name__ == "__main__":
    main()
