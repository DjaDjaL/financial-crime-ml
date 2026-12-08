"""The LangGraph engine behaves like the hand-written harness (same scripted model -> same result), and the
human-review node pauses and resumes. Runs where langgraph is installed (uv --extra agent)."""

import datetime as dt
import json

import pytest

pytest.importorskip("langgraph")

from fincrime.agent.graph_agent import build_graph, run_case_graph  # noqa: E402
from fincrime.agent.harness import RunResult, run_case  # noqa: E402
from fincrime.agent.llm import ScriptedLLM  # noqa: E402
from fincrime.agent.tools import ToolBox  # noqa: E402
from fincrime.agent.tracing import NoTracer  # noqa: E402

CFG = {"max_steps": 3, "max_report_retries": 2, "max_tokens": 100, "prompt_version": "v2"}
T0 = dt.datetime(2022, 9, 14, 12, 0)


class FakeStore:
    def alert(self, alert_id):
        return {"alert_id": alert_id, "tx_id": 1, "timestamp": T0, "from_key": "1|A", "to_key": "2|B",
                "from_entity_type": "Corporation", "to_entity_type": "Individual", "amount_usd": 9700.0,
                "amount_paid": 9700.0, "payment_currency": "US Dollar", "amount_received": 9700.0,
                "receiving_currency": "US Dollar", "payment_format": "ACH", "score_final": 0.9, "probability": 0.9,
                "reasons": json.dumps([{"feature": "new_pair", "value": 1.0, "contribution": 3.5}])}

    def account_profile(self, account, cut):
        return {"account": account}

    def transactions(self, account, cut, direction, days, limit, min_usd=0.0):
        return {"transactions": [{"tx_id": 10}, {"tx_id": 11}]}

    def pair_history(self, a, b, cut, limit):
        return {"transactions": []}

    def upstream(self, account, cut, hours, limit):
        return {"payers": []}


def report(ids, conf=0.2, rec="close"):
    return {"type": "tool_use", "id": "r", "name": "submit_report", "input": {
        "alert_id": "T-1", "recommendation": rec, "confidence": conf, "typology": "NONE",
        "indicators": ["established relationship"],
        "evidence": [{"tx_id": i, "observation": "a payment seen in the tools"} for i in ids],
        "summary": "The sender has paid this receiver regularly; the alerted amount is in line with past payments.",
        "limitations": "History before the data start is unknown."}}


SCRIPT = [
    [{"type": "tool_use", "id": "a", "name": "list_transactions", "input": {"account": "1|A", "direction": "both"}}],
    [{"type": "text", "text": "thinking aloud"}],  # plain text -> nudge
    [report([99])],  # invented citation -> rejected
    [report([10, 1])],  # accepted
]


def test_graph_matches_harness_on_the_same_script():
    h = run_case(ScriptedLLM(SCRIPT), "fake", ToolBox(FakeStore(), "T-1"), "agent", CFG)
    g = run_case_graph(ScriptedLLM(SCRIPT), "fake", ToolBox(FakeStore(), "T-1"), "agent", CFG)
    assert g.status == h.status == "ok" and g.engine == "langgraph"
    assert g.report == h.report and g.llm_calls == h.llm_calls == 4
    assert g.report_errors == h.report_errors and len(g.report_errors) == 1
    assert [m["role"] for m in g.messages] == [m["role"] for m in h.messages]


def test_human_review_pauses_and_resumes():
    from langgraph.types import Command

    res = RunResult(alert_id="T-1", model="fake", mode="single")
    graph, initial, config, _ = build_graph(ScriptedLLM([[report([1], 0.6, "escalate")]]), "fake",
                                            ToolBox(FakeStore(), "T-1"), "single", CFG, res, NoTracer(),
                                            human_review=True)
    out = graph.invoke(initial, config)
    assert out["__interrupt__"][0].value["recommendation"] == "escalate"  # paused, waiting for a human
    assert graph.get_state(config).next == ("human_review",)
    graph.invoke(Command(resume={"decision": "close", "note": "known supplier"}), config)
    assert res.report["human_decision"]["decision"] == "close"
    assert len(list(graph.get_state_history(config))) >= 3  # one checkpoint per step
