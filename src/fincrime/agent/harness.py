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
from fincrime.agent.tools import TOOL_SPECS, ToolBox


@dataclass
class RunResult:
    alert_id: str
    model: str
    mode: str
    tag: str = "v1"  # experiment label: prompt version and variants (e.g. v2_noscore)
    status: str = "no_report"  # ok | invalid_report | no_report | error
    report: dict[str, Any] | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    report_errors: list[list[str]] = field(default_factory=list)  # one list per rejected submission
    untraced_numbers: list[str] = field(default_factory=list)
    llm_calls: int = 0
    usage: dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0
    error: str | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)  # full trajectory (SFT data later)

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


def run_case(llm: LLM, model: str, box: ToolBox, mode: str, cfg: dict[str, Any]) -> RunResult:
    """Investigate one alert. Never raises: an API or code error is recorded in the result."""
    res = RunResult(alert_id=box.alert_id, model=model, mode=mode, tag=cfg.get("tag", "v1"))
    t0 = time.time()
    outputs: list[str] = []  # every tool output text, for the untraced-numbers metric
    try:
        alert_text, _ = box.call("get_alert", {})
        outputs.append(alert_text)
        if mode == "single":
            pack = json.dumps(evidence_pack(box), default=str)
            outputs.append(pack)
            first = prompts.single_call_message(alert_text, pack)
            messages: list[dict[str, Any]] = [{"role": "user", "content": first}]
            tools = [REPORT_TOOL]
        elif mode == "agent":
            messages = [{"role": "user", "content": prompts.task_message(alert_text)}]
            tools = [*TOOL_SPECS, REPORT_TOOL]
        else:
            raise ValueError(f"unknown mode {mode}")
        rounds, nudged = 0, False
        max_turns = cfg["max_steps"] + cfg["max_report_retries"] + 3
        for _ in range(max_turns):
            resp = llm.create(model=model, system=prompts.SYSTEMS[cfg.get("prompt_version", "v1")],
                              messages=messages, tools=tools,
                              max_tokens=cfg["max_tokens"])  # fmt: skip
            res.llm_calls += 1
            _add_usage(res.usage, resp.usage)
            messages.append({"role": "assistant", "content": resp.content})
            uses = [b for b in resp.content if b.get("type") == "tool_use"]
            if not uses:
                if nudged:
                    break
                nudged = True
                messages.append({"role": "user", "content": prompts.NUDGE})
                continue
            results, done = [], False
            for u in uses:
                if u["name"] == "submit_report":
                    rep, errors = validate_report(u["input"], box.alert_id, box.seen_ids,
                                                  cfg.get("prompt_version", "v1") != "v1")  # fmt: skip
                    if rep is not None:
                        res.report, res.status, done = rep.model_dump(), "ok", True
                        text = " ".join([rep.summary, *rep.indicators, *[e.observation for e in rep.evidence]])
                        res.untraced_numbers = untraced_numbers(text, outputs)
                        results.append({"type": "tool_result", "tool_use_id": u["id"], "content": "Report accepted."})
                    else:
                        res.report_errors.append(errors)
                        res.status = "invalid_report"
                        results.append({"type": "tool_result", "tool_use_id": u["id"], "is_error": True,
                                        "content": "Report rejected, fix and resubmit:\n- " + "\n- ".join(errors)})
                elif rounds >= cfg["max_steps"]:
                    results.append({"type": "tool_result", "tool_use_id": u["id"], "is_error": True,
                                    "content": "Tool budget exhausted: call submit_report now."})  # fmt: skip
                else:
                    text, is_err = box.call(u["name"], u.get("input") or {})
                    outputs.append(text)
                    results.append({"type": "tool_result", "tool_use_id": u["id"], "content": text,
                                    **({"is_error": True} if is_err else {})})  # fmt: skip
            if any(u["name"] != "submit_report" for u in uses):
                rounds += 1
            messages.append({"role": "user", "content": results})
            if done or len(res.report_errors) > cfg["max_report_retries"]:
                break
    except Exception as e:  # noqa: BLE001 - one failed case must not stop a batch of 60
        res.status, res.error = "error", f"{type(e).__name__}: {e}"
    res.tool_calls = box.calls
    res.messages = messages if "messages" in locals() else []
    res.seconds = time.time() - t0
    return res
