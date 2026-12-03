"""2B prototype, phase 9: a hand-written agent harness that investigates one alert.

Run after p2b_01:  uv run python notebooks/prototype/p2b_03_agent_harness.py [--alerts 5]
- With ANTHROPIC_API_KEY set (and `uv add anthropic`), it calls the real model through the SDK.
- Without a key, it uses a scripted FakeLLM that follows the same protocol (useful for tests, free).

Design choices:
- tools are read-only Python functions returning short JSON summaries (never raw tables);
- the label column 'is_laundering' is never exposed to the tools (no leakage);
- the final note is validated with Pydantic; every number in it must appear in a tool output;
- every step is logged to a JSONL trace (reports/agent_trace.jsonl).
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from aml_common import load_df, load_transactions

MAX_STEPS = 6
TRACE = Path("reports/agent_trace.jsonl")

# ------------------------------------------------------------------ data access (read-only)
TX = load_transactions().drop(columns=["is_laundering"])   # the agent never sees the label
TX = TX[~TX["is_self"]]
ALERTS = load_df("alerts").drop(columns=["label"]).set_index("alert_id")


def get_alert(alert_id: int) -> dict:
    a = ALERTS.loc[alert_id]
    return {"alert_id": int(alert_id), "account": a["account"], "day": str(a["day"].date()),
            "rules": [r for r in ("fan_out", "fan_in", "round_trip") if a[f"rule_{r}"] == 1],
            "distinct_receivers": int(a["distinct_out"]), "distinct_senders": int(a["distinct_in"])}


def get_account_summary(account: str, day: str) -> dict:
    d = pd.Timestamp(day)
    out = TX[(TX["src"] == account) & (TX["day"] == d)]
    inc = TX[(TX["dst"] == account) & (TX["day"] == d)]
    return {"account": account, "day": day, "n_sent": len(out), "n_received": len(inc),
            "total_sent": round(float(out["amount_paid"].sum()), 2),
            "total_received": round(float(inc["amount_received"].sum()), 2),
            "formats_sent": out["fmt"].value_counts().to_dict(),
            "currencies_sent": sorted(out["pay_ccy"].unique().tolist())}


def get_counterparties(account: str, day: str, top: int = 5) -> dict:
    d = pd.Timestamp(day)
    out = TX[(TX["src"] == account) & (TX["day"] == d)]
    top_dst = out.groupby("dst")["amount_paid"].sum().nlargest(top).round(2)
    return {"account": account, "day": day, "top_receivers": top_dst.to_dict(),
            "receivers_seen_before": int(TX[(TX["src"] == account) & (TX["day"] < d)]["dst"]
                                          .isin(out["dst"]).sum())}


TOOLS = {"get_alert": get_alert, "get_account_summary": get_account_summary,
         "get_counterparties": get_counterparties}
TOOL_SPECS = [
    {"name": "get_alert", "description": "Rules fired and key counts for an alert.",
     "input_schema": {"type": "object", "properties": {"alert_id": {"type": "integer"}}, "required": ["alert_id"]}},
    {"name": "get_account_summary", "description": "Totals, formats and currencies sent and received by an account on a day.",
     "input_schema": {"type": "object", "properties": {"account": {"type": "string"}, "day": {"type": "string"}},
                      "required": ["account", "day"]}},
    {"name": "get_counterparties", "description": "Largest receivers of the account that day and whether they are new.",
     "input_schema": {"type": "object", "properties": {"account": {"type": "string"}, "day": {"type": "string"}},
                      "required": ["account", "day"]}},
]


# ------------------------------------------------------------------ output schema and checks
class CaseNote(BaseModel):
    alert_id: int
    summary: str = Field(max_length=800)
    risk_indicators: list[str]
    suggested_next_step: str = Field(pattern="^(escalate|request_information|close_with_reason)$")
    figures_used: list[float]


FORBIDDEN = re.compile(r"\b(guilty|criminal|launderer|definitely laundering)\b", re.I)


def deterministic_checks(note: CaseNote, tool_outputs: list[str]) -> list[str]:
    issues = []
    evidence = " ".join(tool_outputs)
    for x in note.figures_used:
        if f"{x:g}" not in evidence and f"{x:.2f}" not in evidence and str(int(x)) not in evidence:
            issues.append(f"figure {x} not found in any tool output")
    if FORBIDDEN.search(note.summary):
        issues.append("forbidden wording (asserts guilt)")
    return issues


# ------------------------------------------------------------------ LLM clients
SYSTEM = ("You are an AML investigation assistant. Use the tools to gather evidence about the alert, then reply "
          "ONLY with a JSON object with keys alert_id, summary, risk_indicators, suggested_next_step "
          "(escalate | request_information | close_with_reason), figures_used (numbers you quoted). "
          "Describe suspicion, never assert guilt. Quote only numbers returned by the tools.")


class FakeLLM:
    """Scripted stand-in: calls the three tools in order, then writes a note from their outputs."""
    def run(self, alert_id, call_tool):
        a = call_tool("get_alert", {"alert_id": alert_id})
        s = call_tool("get_account_summary", {"account": a["account"], "day": a["day"]})
        c = call_tool("get_counterparties", {"account": a["account"], "day": a["day"]})
        risky = a["distinct_receivers"] >= 5 and c["receivers_seen_before"] == 0
        return json.dumps({
            "alert_id": alert_id,
            "summary": (f"Account sent {s['n_sent']} payments totalling {s['total_sent']} to "
                        f"{a['distinct_receivers']} distinct receivers on {a['day']}; rules fired: {a['rules']}."),
            "risk_indicators": a["rules"] + (["all receivers new"] if risky else []),
            "suggested_next_step": "escalate" if risky else "request_information",
            "figures_used": [s["n_sent"], s["total_sent"], a["distinct_receivers"]]})


class AnthropicLLM:
    def __init__(self, model):
        import anthropic
        self.client, self.model = anthropic.Anthropic(), model

    def run(self, alert_id, call_tool):
        msgs = [{"role": "user", "content": f"Investigate alert {alert_id}."}]
        for _ in range(MAX_STEPS):
            r = self.client.messages.create(model=self.model, max_tokens=800, system=SYSTEM,
                                            tools=TOOL_SPECS, messages=msgs)
            if r.stop_reason != "tool_use":
                return "".join(b.text for b in r.content if b.type == "text")
            results = []
            for b in r.content:
                if b.type == "tool_use":
                    results.append({"type": "tool_result", "tool_use_id": b.id,
                                    "content": json.dumps(call_tool(b.name, b.input), default=str)})
            msgs += [{"role": "assistant", "content": r.content}, {"role": "user", "content": results}]
        return '{"error": "max steps reached"}'


# ------------------------------------------------------------------ harness loop
def investigate(llm, alert_id: int) -> dict:
    tool_outputs, t0 = [], time.time()

    def call_tool(name, args):
        if name not in TOOLS:                       # allow-list
            raise ValueError(f"tool not allowed: {name}")
        result = TOOLS[name](**args)
        tool_outputs.append(json.dumps(result, default=str))
        with TRACE.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"alert_id": alert_id, "tool": name, "args": args, "result": result}, default=str) + "\n")
        return result

    raw = llm.run(alert_id, call_tool)
    try:
        note = CaseNote.model_validate_json(raw[raw.find("{"): raw.rfind("}") + 1])
        issues = deterministic_checks(note, tool_outputs)
    except ValidationError as e:
        note, issues = None, [f"schema error: {e.errors()[0]['msg']}"]
    status = "ok" if not issues else "human_review"
    return {"alert_id": alert_id, "status": status, "issues": issues, "n_tool_calls": len(tool_outputs),
            "seconds": round(time.time() - t0, 2), "note": note.model_dump() if note else raw[:300]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--alerts", type=int, default=5)
    ap.add_argument("--model", default=os.getenv("AGENT_MODEL", "claude-sonnet-5-5"))
    args = ap.parse_args()
    TRACE.parent.mkdir(exist_ok=True)
    TRACE.write_text("", encoding="utf-8")
    llm = AnthropicLLM(args.model) if os.getenv("ANTHROPIC_API_KEY") else FakeLLM()
    print("LLM:", type(llm).__name__)
    ids = ALERTS.sort_values("n_rules", ascending=False).index[: args.alerts]
    results = [investigate(llm, int(i)) for i in ids]
    for r in results:
        print(json.dumps(r, indent=1, default=str)[:900], "\n")
    print("status counts:", pd.Series([r["status"] for r in results]).value_counts().to_dict())
    print("trace written to", TRACE)
