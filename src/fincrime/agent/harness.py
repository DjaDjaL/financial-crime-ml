"""The custom harness: our own agent loop, written by hand before LangGraph (project 2B, step 7).

Why write it by hand first: an agent is "a model in a loop with tools". Writing the loop shows every decision a
framework hides (when to stop, what to do with a bad tool call, how many steps, how to account tokens), and gives a
baseline to compare LangGraph against in step 8 (same tools, same prompt, same cases).

Two modes, same output (`RunResult`):
- "single" (baseline): one shot. We fetch a fixed evidence pack ourselves (alert, both profiles, pair history,
  recent payments, upstream funding) and the model only writes the report. Cheap, predictable, but it cannot follow
  a lead.
- "agent": the model chooses its tools. The loop:
    1. send system + messages + tools; 2. append the assistant turn (thinking blocks included, unchanged);
    3. run every tool_use block, answer with tool_result blocks (in one user turn, as the API requires);
    4. submit_report -> validate (guardrails.validate_report); invalid -> errors sent back as a tool_result with
       is_error, at most `max_report_retries` times; valid -> stop;
    5. no tool call -> one nudge ("call submit_report"); 6. after `max_steps` tool rounds, data tools answer
       "budget exhausted, submit now".
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from fincrime.agent import prompts
from fincrime.agent.guardrails import untraced_numbers, validate_report
from fincrime.agent.llm import LLM
from fincrime.agent.schemas import REPORT_TOOL
from fincrime.agent.tools import PAST_CASES_TOOL, RAG_TOOL, STRUCTURE_TOOL, TOOL_SPECS, ToolBox
from fincrime.agent.tracing import NoTracer, Tracer


@dataclass
class RunResult:
    alert_id: str
    model: str
    mode: str
    tag: str = "v1"  # experiment label: prompt version and variants (e.g. v2_noscore)
    engine: str = "harness"  # harness (our loop) | langgraph
    trace_id: str | None = None  # Langfuse trace, when tracing is on
    status: str = "no_report"  # ok | invalid_report | no_report | error | refused (step 17: the API declined)
    report: dict[str, Any] | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    report_errors: list[list[str]] = field(default_factory=list)  # one list per rejected submission
    untraced_numbers: list[str] = field(default_factory=list)
    llm_calls: int = 0
    usage: dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0
    error: str | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)  # full trajectory (SFT data later)
    guidance: list[str] = field(default_factory=list)  # step 9: ids of the guidance passages retrieved
    review: dict[str, Any] | None = None  # step 11: maker-checker log (reviews, successive reports, reviewer cost)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _add_usage(total: dict[str, int], u: dict[str, int]) -> None:
    for k, v in u.items():
        total[k] = total.get(k, 0) + int(v)


def evidence_pack(box: ToolBox) -> dict[str, Any]:
    """The fixed context of the single-call baseline: what a careful analyst would pull first."""
    s, r = box.alert["from_key"], box.alert["to_key"]
    pack = {}
    for name, tool, args in (
        ("sender_profile", "get_account_profile", {"account": s}),
        ("receiver_profile", "get_account_profile", {"account": r}),
        ("pair_history", "get_pair_history", {"account_a": s, "account_b": r}),
        ("sender_recent_payments", "list_transactions", {"account": s, "direction": "both", "days": 7}),
        ("receiver_recent_payments", "list_transactions", {"account": r, "direction": "both", "days": 7}),
        ("sender_funding", "trace_funds_upstream", {"account": s, "hours": 72}),
    ):
        text, _ = box.call(tool, args)
        pack[name] = json.loads(text)
    return pack


@dataclass
class CaseSetup:
    """What both engines (our loop and LangGraph) need to start a case."""

    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    outputs: list[str]  # every tool output text, for the untraced-numbers metric


def start_case(box: ToolBox, mode: str) -> CaseSetup:
    """First user message and tool list, for 'single' (fixed evidence pack) or 'agent' (free tools)."""
    alert_text, _ = box.call("get_alert", {})
    outputs = [alert_text]
    if mode == "single":
        pack = json.dumps(evidence_pack(box), default=str)
        outputs.append(pack)
        return CaseSetup([{"role": "user", "content": prompts.single_call_message(alert_text, pack)}], [REPORT_TOOL],
                         outputs)  # fmt: skip
    if mode == "agent":
        rag = [RAG_TOOL] if box.retriever is not None else []  # step 9: guidance search as one more tool
        past = [PAST_CASES_TOOL] if getattr(box, "past_cases", None) is not None else []  # step 12: past alerts
        shape = [STRUCTURE_TOOL] if getattr(box, "structure", False) else []  # step 13: shape of the flows
        return CaseSetup([{"role": "user", "content": prompts.task_message(alert_text)}],
                         [*TOOL_SPECS, *rag, *past, *shape, REPORT_TOOL], outputs)  # fmt: skip
    if mode in ("explain", "explain_single"):  # step 14: explain the models' outputs (fincrime.agent.explain)
        from fincrime.agent import explain as ex

        if not box.explain:
            raise ValueError(f"mode {mode!r} needs ToolBox(explain=...)")
        final = ex.EXPLAIN_TOOL_PROB if box.explain.get("prob") else ex.EXPLAIN_TOOL
        if mode == "explain":  # the agent: free tools
            return CaseSetup([{"role": "user", "content": ex.explain_task_message(alert_text)}],
                             [*TOOL_SPECS, STRUCTURE_TOOL, final], outputs)  # fmt: skip
        pack = evidence_pack(box)  # one call: the step-7 fixed pack + the shape of the flows
        pack["structure_72h"] = json.loads(box.call("summarize_structure", {})[0])
        text = json.dumps(pack, default=str)
        outputs.append(text)
        return CaseSetup([{"role": "user", "content": ex.explain_single_message(alert_text, text)}], [final], outputs)
    raise ValueError(f"unknown mode {mode}")


class RefusedError(Exception):
    """The API declined to answer (stop_reason "refusal"): the case stops, with status "refused"."""


def call_model(llm: LLM, model: str, cfg: dict[str, Any], setup: CaseSetup, res: RunResult,
               tracer: Tracer) -> list[dict[str, Any]]:  # fmt: skip
    """One model call: appends the assistant turn (thinking blocks unchanged) and returns its tool_use blocks."""
    with tracer.generation(model, res.llm_calls + 1) as gen:
        resp = llm.create(model=model, system=prompts.SYSTEMS[cfg.get("prompt_version", "v1")],
                          messages=setup.messages, tools=setup.tools, max_tokens=cfg["max_tokens"])  # fmt: skip
        gen.update(output=[b for b in resp.content if b.get("type") != "thinking"], usage=resp.usage)
    res.llm_calls += 1
    _add_usage(res.usage, resp.usage)
    if resp.stop_reason == "refusal":  # step 17: recorded as such, never as "the model wrote no report"
        res.status, res.error = "refused", f"refusal: {resp.stop_details}"
        raise RefusedError(res.error)
    setup.messages.append({"role": "assistant", "content": resp.content})
    return [b for b in resp.content if b.get("type") == "tool_use"]


def act(uses: list[dict[str, Any]], box: ToolBox, cfg: dict[str, Any], setup: CaseSetup, res: RunResult,
        rounds: int, tracer: Tracer) -> tuple[bool, bool]:  # fmt: skip
    """Answer every tool_use of one assistant turn in ONE user turn (API rule).

    Returns (report accepted, this was a data-tool round). Updates `res` (report, status, errors).
    """
    results, done = [], False
    final = setup.tools[-1]["name"]  # submit_report, or submit_explanation in mode 'explain' (step 14)
    for u in uses:
        if u["name"] == "submit_explanation" and final == "submit_explanation":
            from fincrime.agent import explain as ex

            rep, errors = ex.validate_explanation(u["input"], box.alert_id, box.seen_ids,
                                                  box.explain["allowed_features"], box.explain.get("prob", False))  # noqa: E501  # fmt: skip
            tracer.event("guardrails", {"accepted": rep is not None, "errors": errors})
            if rep is not None:
                res.report, res.status, done = rep.model_dump(), "ok", True
                res.untraced_numbers = untraced_numbers(ex.explanation_text(rep), setup.outputs)
                results.append({"type": "tool_result", "tool_use_id": u["id"], "content": "Case file accepted."})
            else:
                res.report_errors.append(errors)
                res.status = "invalid_report"
                results.append({"type": "tool_result", "tool_use_id": u["id"], "is_error": True,
                                "content": "Case file rejected, fix and resubmit:\n- " + "\n- ".join(errors)})
        elif u["name"] == "submit_report":
            rep, errors = validate_report(u["input"], box.alert_id, box.seen_ids,
                                          cfg.get("prompt_version", "v1") != "v1")  # fmt: skip
            tracer.event("guardrails", {"accepted": rep is not None, "errors": errors})
            if rep is not None:
                res.report, res.status, done = rep.model_dump(), "ok", True
                text = " ".join([rep.summary, *rep.indicators, *[e.observation for e in rep.evidence]])
                res.untraced_numbers = untraced_numbers(text, setup.outputs)
                results.append({"type": "tool_result", "tool_use_id": u["id"], "content": "Report accepted."})
            else:
                res.report_errors.append(errors)
                res.status = "invalid_report"
                results.append({"type": "tool_result", "tool_use_id": u["id"], "is_error": True,
                                "content": "Report rejected, fix and resubmit:\n- " + "\n- ".join(errors)})
        elif rounds >= cfg["max_steps"]:
            results.append({"type": "tool_result", "tool_use_id": u["id"], "is_error": True,
                            "content": f"Tool budget exhausted: call {final} now."})  # fmt: skip
        else:
            with tracer.tool(u["name"], u.get("input") or {}) as t:
                text, is_err = box.call(u["name"], u.get("input") or {})
                t.update(output=text[:2000], error=is_err)
            setup.outputs.append(text)
            results.append({"type": "tool_result", "tool_use_id": u["id"], "content": text,
                            **({"is_error": True} if is_err else {})})  # fmt: skip
    setup.messages.append({"role": "user", "content": results})
    return done, any(u["name"] not in ("submit_report", "submit_explanation") for u in uses)


def run_case(llm: LLM, model: str, box: ToolBox, mode: str, cfg: dict[str, Any],
             tracer: Tracer | None = None) -> RunResult:  # fmt: skip
    """Investigate one alert with our own loop. Never raises: an API or code error is recorded in the result."""
    tracer = tracer or NoTracer()
    res = RunResult(alert_id=box.alert_id, model=model, mode=mode, tag=cfg.get("tag", "v1"))
    t0 = time.time()
    setup = None
    with tracer.case(box.alert_id, model, mode, res.tag, engine="harness") as case:
        try:
            setup = start_case(box, mode)
            rounds, nudged = 0, False
            for _ in range(cfg["max_steps"] + cfg["max_report_retries"] + 3):
                uses = call_model(llm, model, cfg, setup, res, tracer)
                if not uses:
                    if nudged:
                        break
                    nudged = True
                    nudge = prompts.NUDGE if not mode.startswith("explain") else "Please call submit_explanation now; do not answer in plain text."  # noqa: E501
                    setup.messages.append({"role": "user", "content": nudge})
                    continue
                done, tool_round = act(uses, box, cfg, setup, res, rounds, tracer)
                rounds += int(tool_round)
                if done or len(res.report_errors) > cfg["max_report_retries"]:
                    break
        except RefusedError:
            pass  # status and error already set
        except Exception as e:  # noqa: BLE001 - one failed case must not stop a batch of 60
            res.status, res.error = "error", f"{type(e).__name__}: {e}"
        res.tool_calls = box.calls
        res.guidance = list(box.guidance_seen)
        res.messages = setup.messages if setup else []
        res.seconds = time.time() - t0
        case.update(output=res.report, status=res.status)
        res.trace_id = case.trace_id
    return res
