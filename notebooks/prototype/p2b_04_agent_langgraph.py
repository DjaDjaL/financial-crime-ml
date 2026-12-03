"""2B prototype, phase 9 (bis): the same investigation as a LangGraph state graph.

Run after p2b_01:  uv sync --extra agent  then  uv run python notebooks/prototype/p2b_04_agent_langgraph.py
Nodes: collect (deterministic tool calls) -> draft (LLM or FakeLLM) -> check (schema + numbers)
       -> route: high risk or failed checks go to human_review, the rest to done.
Compared with the hand-written harness: the flow is fixed by the graph (a workflow with an LLM step),
state is explicit, and the checkpointer lets a run be resumed or inspected step by step.
"""
import json
import os
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from p2b_03_agent_harness import (ALERTS, CaseNote, FakeLLM, deterministic_checks, get_account_summary,
                                  get_alert, get_counterparties)


class State(TypedDict, total=False):
    alert_id: int
    evidence: dict
    draft: str
    note: dict
    issues: list[str]
    status: str


def collect(state: State) -> State:
    a = get_alert(state["alert_id"])
    evidence = {"alert": a,
                "summary": get_account_summary(a["account"], a["day"]),
                "counterparties": get_counterparties(a["account"], a["day"])}
    return {"evidence": evidence}


def draft(state: State) -> State:
    ev = state["evidence"]
    if os.getenv("ANTHROPIC_API_KEY"):
        import anthropic
        client = anthropic.Anthropic()
        r = client.messages.create(
            model=os.getenv("AGENT_MODEL", "claude-sonnet-5-5"), max_tokens=800,
            system=("Write an AML case note as JSON with keys alert_id, summary, risk_indicators, "
                    "suggested_next_step (escalate | request_information | close_with_reason), figures_used. "
                    "Use only numbers present in the evidence. Never assert guilt."),
            messages=[{"role": "user", "content": json.dumps(ev, default=str)}])
        text = "".join(b.text for b in r.content if b.type == "text")
    else:  # reuse the scripted model, fed from the collected evidence
        text = FakeLLM().run(state["alert_id"], lambda name, args: {
            "get_alert": ev["alert"], "get_account_summary": ev["summary"],
            "get_counterparties": ev["counterparties"]}[name])
    return {"draft": text}


def check(state: State) -> State:
    raw = state["draft"]
    try:
        note = CaseNote.model_validate_json(raw[raw.find("{"): raw.rfind("}") + 1])
    except ValidationError as e:
        return {"issues": [f"schema error: {e.errors()[0]['msg']}"], "note": {}}
    outputs = [json.dumps(v, default=str) for v in state["evidence"].values()]
    return {"note": note.model_dump(), "issues": deterministic_checks(note, outputs)}


def route(state: State) -> str:
    high_risk = state.get("note", {}).get("suggested_next_step") == "escalate"
    return "human_review" if state["issues"] or high_risk else "done"


def human_review(state: State) -> State:
    # in a real system: interrupt() here and wait for the analyst's decision
    return {"status": "pending_human_review"}


def done(state: State) -> State:
    return {"status": "drafted"}


graph = StateGraph(State)
for name, fn in [("collect", collect), ("draft", draft), ("check", check),
                 ("human_review", human_review), ("done", done)]:
    graph.add_node(name, fn)
graph.add_edge(START, "collect")
graph.add_edge("collect", "draft")
graph.add_edge("draft", "check")
graph.add_conditional_edges("check", route, {"human_review": "human_review", "done": "done"})
graph.add_edge("human_review", END)
graph.add_edge("done", END)
app = graph.compile(checkpointer=InMemorySaver())

if __name__ == "__main__":
    for i, alert_id in enumerate(ALERTS.sort_values("n_rules", ascending=False).index[:5]):
        config = {"configurable": {"thread_id": f"alert-{alert_id}"}}
        result = app.invoke({"alert_id": int(alert_id)}, config)
        print(alert_id, result["status"], result.get("issues"), "|", result.get("note", {}).get("summary", "")[:120])
    # the checkpointer keeps every step: inspect the history of the last run
    history = list(app.get_state_history(config))
    print("steps saved for the last alert:", len(history))
