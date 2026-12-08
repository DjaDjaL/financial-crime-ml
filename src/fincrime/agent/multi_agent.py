"""Two agents, maker and checker, as a LangGraph graph (project 2B, step 11).

The four-eyes principle of every AML team, written as agents:
- the INVESTIGATOR (maker) is the step-7 agent, unchanged (prompt v2, same five data tools, same report schema and
  guardrails); it writes the level-1 report;
- the REVIEWER (checker) is a second agent with its own prompt and the SAME read-only data tools: it plays the
  level-2 reviewer, verifies the report against the data, and either ACCEPTS it or CHALLENGES it with objections;
- if challenged, the objections go back to the investigator, who may investigate again and must resubmit (keeping
  its decision is allowed if it answers the objections); at most `max_review_rounds` challenges, then the case is
  marked "disagreement" (in production: a human decides).

Why this shape and not "many specialist agents": an alert investigation is a small, read-only task that one agent
already covers (step 7); what a bank adds on top of one analyst is a second pair of eyes, independent of the first.
The reviewer starts from a fresh context (it does not see the investigator's reasoning, only the alert and the
report), which is the point: it must re-derive, not re-read.

The graph:

    START -> investigator <-> inv_tools --(report accepted)--> reviewer <-> rev_tools --(accept)--> END
                 ^                                                            |
                 +------------------- feedback (objections) <--(challenge)---+--(rounds exhausted)--> END

Why LangGraph here, when step 8 found it unnecessary for one agent: two agents with their own prompts, tools and
contexts, a shared state (report, objections, round counter), a loop with a conditional exit, and a natural place
for a human at the end. This is the control flow a framework is for; written by hand it becomes a nest of flags.
"""

from __future__ import annotations

import json
import time
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field, ValidationError, model_validator

from fincrime.agent import prompts
from fincrime.agent.harness import CaseSetup, RunResult, _add_usage, act, call_model, start_case
from fincrime.agent.llm import LLM
from fincrime.agent.tools import TOOL_SPECS, ToolBox
from fincrime.agent.tracing import NoTracer, Tracer

REVIEWER_SYSTEM = """You are a senior (level-2) anti-money-laundering reviewer in a bank. A level-1 investigator \
reviewed a transaction-monitoring alert and wrote a report. Your job is to check that report independently and \
either ACCEPT it or CHALLENGE it.

Facts about this data (synthetic, IBM AMLworld): accounts are 'bank|account' keys; the data starts on 2022-09-01, so \
every account looks new at the start and earlier history is unknown (not a red flag by itself); there is no customer \
(KYC) information; payment format (ACH) and currency-exchange reasons of the detection model are simulator \
artefacts with little evidential weight. The detection model's score and reasons are an input, not a decision.

What to check, using the same read-only tools as the investigator (verify, do not trust):
1. Evidence: do the cited transactions and figures match the data? Is something important missing (a large or \
fast outflow, funds coming from many or young accounts, money returning to the sender)?
2. Benign explanations: were plausible ordinary explanations considered (regular established relationship, amounts \
in line with history)?
3. Decision: escalation needs at least one concrete flow indicator (pass-through, fan-in/out, cycle, layering); \
closure needs the activity to be reasonably explained. Is the recommendation the one these facts support?
4. Confidence: is it calibrated (escalate if and only if confidence >= 0.5)?

Rules:
- Be independent: do not defer to the investigator or to the model score. Re-derive the conclusion from the data.
- CHALLENGE only for substantive problems that could change the decision or make the file unacceptable; give 1 to 6 \
specific, checkable objections (cite tx_ids you saw). ACCEPT if the report is adequate, even if you would phrase it \
differently.
- Always state the decision YOU would take (recommended_decision) and your confidence that escalation is right.
- Never state that someone is guilty; never suggest contacting the customer.
- Be efficient: most reviews need 2 to 5 tool calls. Call submit_review exactly once."""

REVIEW_TOOL = {
    "name": "submit_review",
    "description": "Submit your level-2 review of the investigator's report. Call it exactly once.",
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["accept", "challenge"]},
            "objections": {"type": "array", "items": {"type": "string"}},
            "recommended_decision": {"type": "string", "enum": ["escalate", "close"]},
            "confidence": {"type": "number"},
            "rationale": {"type": "string"},
        },
        "required": ["verdict", "objections", "recommended_decision", "confidence", "rationale"],
        "additionalProperties": False,
    },
}

REVIEW_NUDGE = "Please call submit_review now; do not answer in plain text."


class ReviewVerdict(BaseModel):
    verdict: Literal["accept", "challenge"]
    objections: list[str] = Field(max_length=6)
    recommended_decision: Literal["escalate", "close"]
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(min_length=20, max_length=2000)

    @model_validator(mode="after")
    def _objections_when_challenging(self) -> ReviewVerdict:
        if self.verdict == "challenge" and not self.objections:
            raise ValueError("a challenge needs at least one objection")
        if (self.recommended_decision == "escalate") != (self.confidence >= 0.5):
            raise ValueError("recommended_decision must be 'escalate' if and only if confidence >= 0.5")
        return self


def review_message(alert_text: str, report: dict[str, Any], round_no: int) -> str:
    shown = {k: report.get(k) for k in ("recommendation", "confidence", "typology", "indicators", "evidence",
                                        "summary", "limitations")}  # fmt: skip
    head = "Review this level-1 report." if round_no == 1 else (
        f"The investigator revised the report after your objections (review round {round_no}). Review it again.")
    return (head + "\nALERT:\n" + alert_text + "\nREPORT:\n" + json.dumps(shown, ensure_ascii=False, indent=1) +
            "\nVerify with the tools as needed, then call submit_review.")  # fmt: skip


def feedback_message(review: dict[str, Any]) -> str:
    lines = "\n".join(f"- {o}" for o in review["objections"])
    return ("A level-2 reviewer CHALLENGED your report:\n" + lines + "\nRe-examine the case (you may use the tools "
            "again) and call submit_report with a revised report. You may keep your decision if the evidence "
            "supports it, but address every objection in the summary or limitations.")  # fmt: skip


class MakerCheckerState(TypedDict, total=False):
    phase: str  # "investigator" | "reviewer"
    pending: list[dict[str, Any]]
    inv_turns: int
    inv_rounds: int
    rev_turns: int
    rev_rounds: int
    review_round: int
    nudged: bool
    done: bool  # current report accepted by the guardrails
    reviewed: bool  # current review accepted by its schema
    outcome: str  # "accepted" | "disagreement" | "failed"


def build_maker_checker(llm: LLM, model: str, box: ToolBox, cfg: dict[str, Any], res: RunResult, tracer: Tracer,
                        reviewer_model: str | None = None):  # noqa: ANN201  # fmt: skip
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph

    reviewer_model = reviewer_model or model
    inv: CaseSetup = start_case(box, "agent")
    alert_text = box.call("get_alert", {})[0]
    rev = CaseSetup([], [*TOOL_SPECS, REVIEW_TOOL], [alert_text])
    max_turns = cfg["max_steps"] + cfg["max_report_retries"] + 3
    max_rev_steps = cfg.get("reviewer_max_steps", 6)
    max_review_rounds = cfg.get("max_review_rounds", 2)
    log: dict[str, Any] = {"reviews": [], "reports": [], "reviewer_model": reviewer_model, "reviewer_usage": {},
                           "reviewer_calls": 0, "reviewer_errors": []}  # fmt: skip
    res.review = log

    # ---------------------------------------------------------------------------------------- investigator
    def investigator(state: MakerCheckerState) -> MakerCheckerState:
        uses = call_model(llm, model, cfg, inv, res, tracer)
        return {"phase": "investigator", "pending": uses, "inv_turns": state.get("inv_turns", 0) + 1}

    def inv_tools(state: MakerCheckerState) -> MakerCheckerState:
        done, tool_round = act(state["pending"], box, cfg, inv, res, state.get("inv_rounds", 0), tracer)
        if done:
            log["reports"].append(dict(res.report))
        return {"done": done, "pending": [], "inv_rounds": state.get("inv_rounds", 0) + int(tool_round)}

    def inv_nudge(state: MakerCheckerState) -> MakerCheckerState:
        inv.messages.append({"role": "user", "content": prompts.NUDGE})
        return {"nudged": True}

    # ---------------------------------------------------------------------------------------- reviewer
    def reviewer(state: MakerCheckerState) -> MakerCheckerState:
        fresh = state.get("phase") != "reviewer"
        if fresh:  # a new review round starts with a fresh request (the reviewer keeps its own earlier context)
            msg = review_message(alert_text, res.report or {}, state.get("review_round", 0) + 1)
            rev.messages.append({"role": "user", "content": msg})
        with tracer.generation(reviewer_model, log["reviewer_calls"] + 1) as gen:
            resp = llm.create(model=reviewer_model, system=REVIEWER_SYSTEM, messages=rev.messages, tools=rev.tools,
                              max_tokens=cfg["max_tokens"])  # fmt: skip
            gen.update(output=[b for b in resp.content if b.get("type") != "thinking"], usage=resp.usage)
        log["reviewer_calls"] += 1
        _add_usage(log["reviewer_usage"], resp.usage)
        _add_usage(res.usage, resp.usage)  # the case cost includes both agents
        rev.messages.append({"role": "assistant", "content": resp.content})
        uses = [b for b in resp.content if b.get("type") == "tool_use"]
        out: MakerCheckerState = {"phase": "reviewer", "pending": uses, "reviewed": False,
                                  "rev_turns": (0 if fresh else state.get("rev_turns", 0)) + 1}
        if fresh:
            out.update(nudged=False, rev_rounds=0)
        return out

    def rev_tools(state: MakerCheckerState) -> MakerCheckerState:
        results, reviewed, rounds = [], False, state.get("rev_rounds", 0)
        for u in state["pending"]:
            if u["name"] == "submit_review":
                try:
                    v = ReviewVerdict.model_validate(u["input"]).model_dump()
                    log["reviews"].append(v)
                    reviewed = True
                    results.append({"type": "tool_result", "tool_use_id": u["id"], "content": "Review recorded."})
                except ValidationError as e:
                    errs = "; ".join(x["msg"] for x in e.errors())
                    log["reviewer_errors"].append(errs)
                    results.append({"type": "tool_result", "tool_use_id": u["id"], "is_error": True,
                                    "content": "Review rejected, fix and resubmit: " + errs})  # fmt: skip
            elif rounds >= max_rev_steps:
                results.append({"type": "tool_result", "tool_use_id": u["id"], "is_error": True,
                                "content": "Tool budget exhausted: call submit_review now."})  # fmt: skip
            else:
                text, is_err = box.call(u["name"], u.get("input") or {})
                rev.outputs.append(text)
                results.append({"type": "tool_result", "tool_use_id": u["id"], "content": text,
                                **({"is_error": True} if is_err else {})})  # fmt: skip
        rev.messages.append({"role": "user", "content": results})
        n_data = any(u["name"] != "submit_review" for u in state["pending"])
        return {"reviewed": reviewed, "pending": [], "rev_rounds": rounds + int(n_data)}

    def rev_nudge(state: MakerCheckerState) -> MakerCheckerState:
        rev.messages.append({"role": "user", "content": REVIEW_NUDGE})
        return {"nudged": True}

    def feedback(state: MakerCheckerState) -> MakerCheckerState:
        # The investigator's last turn ended with the tool_result "Report accepted."; the objections are added to that
        # same user turn (the API needs alternating roles), then the investigator continues its own conversation.
        last = inv.messages[-1]
        last["content"] = [*last["content"], {"type": "text", "text": feedback_message(log["reviews"][-1])}]
        res.status = "under_review"
        # a revision gets a fresh but smaller tool budget than the first investigation
        inv_rounds = max(0, cfg["max_steps"] - cfg.get("revision_max_steps", 4))
        return {"phase": "investigator", "done": False, "review_round": state.get("review_round", 0) + 1,
                "nudged": False, "inv_rounds": inv_rounds}  # fmt: skip

    def finish(outcome: str):  # noqa: ANN202
        def node(state: MakerCheckerState) -> MakerCheckerState:
            log["outcome"] = outcome
            if res.report is not None and outcome != "failed":
                res.status = "ok"
            return {"outcome": outcome}
        return node

    # ---------------------------------------------------------------------------------------- routing
    def after_investigator(state: MakerCheckerState) -> str:
        if state.get("pending"):
            return "inv_tools"
        if state.get("nudged") or state.get("inv_turns", 0) >= max_turns * (max_review_rounds + 1):
            return "end_failed"
        return "inv_nudge"

    def after_inv_tools(state: MakerCheckerState) -> str:
        if state.get("done"):
            return "reviewer"
        if len(res.report_errors) > cfg["max_report_retries"] * (max_review_rounds + 1):
            return "end_failed"
        return "investigator"

    def after_reviewer(state: MakerCheckerState) -> str:
        if state.get("pending"):
            return "rev_tools"
        if state.get("nudged"):
            return "end_unreviewed"
        return "rev_nudge"

    def after_rev_tools(state: MakerCheckerState) -> str:
        if not state.get("reviewed"):
            if len(log["reviewer_errors"]) > 2 or state.get("rev_turns", 0) >= max_rev_steps + 4:
                return "end_unreviewed"
            return "reviewer"
        if log["reviews"][-1]["verdict"] == "accept":
            return "end_accepted"
        if state.get("review_round", 0) + 1 > max_review_rounds:
            return "end_disagreement"
        return "feedback"

    g = StateGraph(MakerCheckerState)
    for name, fn in (("investigator", investigator), ("inv_tools", inv_tools), ("inv_nudge", inv_nudge),
                     ("reviewer", reviewer), ("rev_tools", rev_tools), ("rev_nudge", rev_nudge),
                     ("feedback", feedback), ("end_accepted", finish("accepted")),
                     ("end_disagreement", finish("disagreement")), ("end_unreviewed", finish("unreviewed")),
                     ("end_failed", finish("failed"))):  # fmt: skip
        g.add_node(name, fn)
    g.add_edge(START, "investigator")
    g.add_conditional_edges("investigator", after_investigator, ["inv_tools", "inv_nudge", "end_failed"])
    g.add_edge("inv_nudge", "investigator")
    g.add_conditional_edges("inv_tools", after_inv_tools, ["reviewer", "investigator", "end_failed"])
    g.add_conditional_edges("reviewer", after_reviewer, ["rev_tools", "rev_nudge", "end_unreviewed"])
    g.add_edge("rev_nudge", "reviewer")
    g.add_conditional_edges("rev_tools", after_rev_tools,
                            ["reviewer", "feedback", "end_accepted", "end_disagreement", "end_unreviewed"])  # fmt: skip
    g.add_edge("feedback", "investigator")
    for end in ("end_accepted", "end_disagreement", "end_unreviewed", "end_failed"):
        g.add_edge(end, END)
    graph = g.compile(checkpointer=InMemorySaver())
    initial: MakerCheckerState = {"phase": "investigator", "pending": [], "inv_turns": 0, "inv_rounds": 0,
                                  "rev_turns": 0, "rev_rounds": 0, "review_round": 0, "nudged": False,
                                  "done": False, "reviewed": False}  # fmt: skip
    budget = (max_turns + max_rev_steps + 6) * (max_review_rounds + 1)
    config = {"configurable": {"thread_id": box.alert_id}, "recursion_limit": 4 * budget + 20}
    return graph, initial, config, inv, rev


def run_case_maker_checker(llm: LLM, model: str, box: ToolBox, mode: str, cfg: dict[str, Any],
                           tracer: Tracer | None = None) -> RunResult:  # fmt: skip
    """Batch version, same contract as harness.run_case (never raises). `mode` must be 'agent'."""
    if mode != "agent":
        raise ValueError("the maker-checker engine runs in agent mode only")
    tracer = tracer or NoTracer()
    res = RunResult(alert_id=box.alert_id, model=model, mode=mode, tag=cfg.get("tag", "v2_mc"), engine="maker_checker")
    t0 = time.time()
    inv = rev = None
    with tracer.case(box.alert_id, model, mode, res.tag, engine="maker_checker") as case:
        try:
            graph, initial, config, inv, rev = build_maker_checker(llm, model, box, cfg, res, tracer,
                                                                   cfg.get("reviewer_model"))  # fmt: skip
            graph.invoke(initial, config)
        except Exception as e:  # noqa: BLE001
            res.status, res.error = "error", f"{type(e).__name__}: {e}"
        res.tool_calls = box.calls
        res.messages = inv.messages if inv else []
        if res.review is not None and rev is not None:
            res.review["messages"] = rev.messages
        res.seconds = time.time() - t0
        case.update(output=res.report, status=res.status)
        res.trace_id = case.trace_id
    return res
