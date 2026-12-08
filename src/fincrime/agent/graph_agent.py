"""The same investigation agent as harness.py, written as a LangGraph graph (project 2B, step 8).

What LangGraph is: a library (LangChain Inc., usable without LangChain) where an agent is a GRAPH. Nodes are Python
functions that read the STATE and return an update; edges say which node runs next, possibly through a routing
function (conditional edge). A COMPILED graph is run with `invoke`; a CHECKPOINTER saves the state after every node,
which gives pause / resume, human approval (`interrupt`), replay and crash recovery (Officiel, LangGraph docs).

Why the SAME agent: to compare engines, not prompts. Nodes reuse the harness building blocks (start_case,
call_model, act), so the model sees exactly the same messages and tools; only the control flow is expressed
differently. Any difference in results then comes from randomness of the model, not from the framework, which is
what step 8 checks (a second harness run measures the run-to-run noise).

The graph (draw it with `graph.get_graph().draw_mermaid()`):

    START -> investigator --(tool_use)--> tools --(report accepted)--> [human_review] -> END
                 ^   |                      |
                 |   +--(plain text)--> nudge (once)            (report rejected, budget left)
                 +--------------------------+-------------------------------------+

What LangGraph adds over our loop, and what it costs
- Adds: the control flow is declared (readable, drawable), state is checkpointed after each node (resume after a
  crash or a pause), `interrupt()` pauses the graph for a human decision and resumes it with `Command(resume=...)`,
  per-node retries and streaming of intermediate steps.
- Costs: a dependency and its upgrades, more lines for a small loop, a recursion limit to set (each node = one
  "super-step"; default 25 would stop long investigations), state that must stay serialisable for the checkpointer.
"""

from __future__ import annotations

import time
from typing import Any, TypedDict

from fincrime.agent import prompts
from fincrime.agent.harness import CaseSetup, RunResult, act, call_model, start_case
from fincrime.agent.llm import LLM
from fincrime.agent.tools import ToolBox
from fincrime.agent.tracing import NoTracer, Tracer


class InvestigationState(TypedDict, total=False):
    messages: list[dict[str, Any]]  # the conversation (checkpointed after each node)
    pending: list[dict[str, Any]]  # tool_use blocks waiting to be executed
    turns: int  # model calls so far
    rounds: int  # data-tool rounds so far
    nudged: bool
    done: bool  # report accepted
    human_decision: dict[str, Any] | None


def build_graph(llm: LLM, model: str, box: ToolBox, mode: str, cfg: dict[str, Any], res: RunResult,
                tracer: Tracer, human_review: bool = False):  # noqa: ANN201  # fmt: skip
    """Compile the graph for ONE case. Objects that cannot be checkpointed (the store, the model client, the
    result being filled) are captured by the node functions (closures), not put in the state."""
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import interrupt

    setup: CaseSetup = start_case(box, mode)
    max_turns = cfg["max_steps"] + cfg["max_report_retries"] + 3

    def investigator(state: InvestigationState) -> InvestigationState:
        uses = call_model(llm, model, cfg, setup, res, tracer)
        return {"pending": uses, "turns": state.get("turns", 0) + 1, "messages": list(setup.messages)}

    def nudge(state: InvestigationState) -> InvestigationState:
        setup.messages.append({"role": "user", "content": prompts.NUDGE})
        return {"nudged": True, "messages": list(setup.messages)}

    def tools(state: InvestigationState) -> InvestigationState:
        done, tool_round = act(state["pending"], box, cfg, setup, res, state.get("rounds", 0), tracer)
        return {"done": done, "rounds": state.get("rounds", 0) + int(tool_round), "pending": [],
                "messages": list(setup.messages)}  # fmt: skip

    def human(state: InvestigationState) -> InvestigationState:
        rep = res.report or {}
        # interrupt() stops the graph here and returns this payload to the caller; the graph waits, saved by the
        # checkpointer, until invoke(Command(resume=...)) brings the human's answer back as the return value.
        decision = interrupt({"alert_id": box.alert_id, "recommendation": rep.get("recommendation"),
                              "confidence": rep.get("confidence"), "typology": rep.get("typology"),
                              "summary": rep.get("summary")})  # fmt: skip
        if res.report is not None:
            res.report["human_decision"] = decision
        return {"human_decision": decision}

    def after_model(state: InvestigationState) -> str:
        if state.get("pending"):
            return "tools"
        if state.get("nudged") or state.get("turns", 0) >= max_turns:
            return END
        return "nudge"

    def after_tools(state: InvestigationState) -> str:
        if state.get("done"):
            return "human_review" if human_review else END
        if len(res.report_errors) > cfg["max_report_retries"] or state.get("turns", 0) >= max_turns:
            return END
        return "investigator"

    g = StateGraph(InvestigationState)
    g.add_node("investigator", investigator)
    g.add_node("nudge", nudge)
    g.add_node("tools", tools)
    g.add_node("human_review", human)
    g.add_edge(START, "investigator")
    g.add_conditional_edges("investigator", after_model, ["tools", "nudge", END])
    g.add_edge("nudge", "investigator")
    g.add_conditional_edges("tools", after_tools, ["investigator", "human_review", END])
    g.add_edge("human_review", END)
    graph = g.compile(checkpointer=InMemorySaver())
    initial: InvestigationState = {"messages": list(setup.messages), "pending": [], "turns": 0, "rounds": 0,
                                   "nudged": False, "done": False, "human_decision": None}  # fmt: skip
    config = {"configurable": {"thread_id": box.alert_id}, "recursion_limit": 4 * max_turns + 10}
    return graph, initial, config, setup


def run_case_graph(llm: LLM, model: str, box: ToolBox, mode: str, cfg: dict[str, Any],
                   tracer: Tracer | None = None) -> RunResult:  # fmt: skip
    """Batch version (no human review): same contract as harness.run_case, never raises."""
    tracer = tracer or NoTracer()
    res = RunResult(alert_id=box.alert_id, model=model, mode=mode, tag=cfg.get("tag", "v1"), engine="langgraph")
    t0 = time.time()
    setup = None
    with tracer.case(box.alert_id, model, mode, res.tag, engine="langgraph") as case:
        try:
            graph, initial, config, setup = build_graph(llm, model, box, mode, cfg, res, tracer)
            graph.invoke(initial, config)
        except Exception as e:  # noqa: BLE001
            res.status, res.error = "error", f"{type(e).__name__}: {e}"
        res.tool_calls = box.calls
        res.messages = setup.messages if setup else []
        res.seconds = time.time() - t0
        case.update(output=res.report, status=res.status)
        res.trace_id = case.trace_id
    return res
