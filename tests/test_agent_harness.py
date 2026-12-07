"""The custom harness and the tool box, with a fake store and a scripted model (no DuckDB, no network)."""

import datetime as dt
import json

from fincrime.agent.harness import run_case
from fincrime.agent.llm import ScriptedLLM
from fincrime.agent.tools import ToolBox, assert_no_label_keys

CFG = {"max_steps": 3, "max_report_retries": 2, "max_tokens": 100}
T0 = dt.datetime(2022, 9, 14, 12, 0)


class FakeStore:
    """Same methods as CaseStore; records the cut-off it receives."""

    def __init__(self):
        self.cuts = []

    def alert(self, alert_id):
        return {"alert_id": alert_id, "tx_id": 1, "timestamp": T0, "from_key": "1|A", "to_key": "2|B",
                "from_entity_type": "Corporation", "to_entity_type": "Individual", "amount_usd": 9700.0,
                "amount_paid": 9700.0, "payment_currency": "US Dollar", "amount_received": 9700.0,
                "receiving_currency": "US Dollar", "payment_format": "ACH", "score_final": 0.9, "probability": 1.0,
                "reasons": json.dumps([{"feature": "new_pair", "value": 1.0, "contribution": 3.5}])}

    def account_profile(self, account, cut):
        self.cuts.append(cut)
        return {"account": account, "sent": {"count_7d": 3}}

    def transactions(self, account, cut, direction, days, limit, min_usd=0.0):
        self.cuts.append(cut)
        return {"account": account, "days": days, "total_matching": 2, "returned": 2,
                "transactions": [{"tx_id": 10, "amount_usd": 5.0}, {"tx_id": 11, "amount_usd": 6.0}]}

    def pair_history(self, a, b, cut, limit):
        return {"total_payments": 0, "transactions": []}

    def upstream(self, account, cut, hours, limit):
        return {"account": account, "window_hours": hours, "payers": [{"payer": "3|C", "example_tx_ids": [12]}]}


def report(evidence_ids, alert_id="T-1"):
    return {"type": "tool_use", "id": "r", "name": "submit_report", "input": {
        "alert_id": alert_id, "recommendation": "close", "confidence": 0.2, "typology": "NONE",
        "indicators": ["established relationship"],
        "evidence": [{"tx_id": i, "observation": "a payment seen in the tools"} for i in evidence_ids],
        "summary": "The sender has paid this receiver regularly; the alerted amount is in line with past payments.",
        "limitations": "History before the data start is unknown."}}


def test_toolbox_clamps_arguments_and_tracks_seen_ids():
    store = FakeStore()
    box = ToolBox(store, "T-1", lookahead_hours=0)
    text, err = box.call("list_transactions", {"account": "1|A", "direction": "sent", "days": 400})
    assert not err and json.loads(text)["days"] == 28  # clamped to 28
    assert box.seen_ids == {10, 11} and store.cuts == [T0]  # cut-off = alert time
    _, err = box.call("get_account_profile", {"account": "no-pipe"})
    assert err  # bad account key -> explained error, not an exception
    alert = json.loads(box.call("get_alert", {})[0])
    assert alert["model"]["calibrated_probability"] == 0.99  # never "100 %"
    assert 1 in box.seen_ids


def test_label_keys_are_refused():
    assert_no_label_keys({"a": [{"b": 1}]})
    try:
        assert_no_label_keys({"x": [{"eval_is_laundering": 1}]})
    except ValueError:
        return
    raise AssertionError("a label key went through")


def test_agent_loop_rejects_invented_citation_then_accepts():
    script = [
        [{"type": "tool_use", "id": "a", "name": "list_transactions",
          "input": {"account": "1|A", "direction": "both"}}],
        [report([99])],  # 99 was never shown: rejected
        [report([10, 1])],  # 10 from the listing, 1 = the alert: accepted
    ]
    llm = ScriptedLLM(script)
    res = run_case(llm, "fake", ToolBox(FakeStore(), "T-1"), "agent", CFG)
    assert res.status == "ok" and res.report["recommendation"] == "close"
    assert len(res.report_errors) == 1 and res.report_errors[0][0].startswith("citations")
    assert res.llm_calls == 3 and [c["tool"] for c in res.tool_calls] == ["get_alert", "list_transactions"]
    # every tool_use got its tool_result in the next user turn, as the API requires
    last_user = res.messages[-1]
    assert last_user["role"] == "user" and last_user["content"][0]["tool_use_id"] == "r"


def test_agent_loop_budget_nudge_and_single_mode():
    calls = {"n": 0}

    def greedy(messages):  # keeps calling tools, then answers in text, then reports
        calls["n"] += 1
        if calls["n"] <= 4:
            return [{"type": "tool_use", "id": f"u{calls['n']}", "name": "get_account_profile",
                     "input": {"account": "1|A"}}]
        if calls["n"] == 5:
            return [{"type": "text", "text": "I think it is fine."}]
        return [report([1])]

    res = run_case(ScriptedLLM(greedy), "fake", ToolBox(FakeStore(), "T-1"), "agent", CFG)
    assert res.status == "ok"
    budget_msgs = [b for m in res.messages if m["role"] == "user" and isinstance(m["content"], list)
                   for b in m["content"] if "budget exhausted" in str(b.get("content", ""))]
    assert len(budget_msgs) == 1  # 4th tool call refused (max_steps = 3)
    single = run_case(ScriptedLLM([[report([12, 1])]]), "fake", ToolBox(FakeStore(), "T-1"), "single", CFG)
    assert single.status == "ok" and single.llm_calls == 1  # 12 came from the evidence pack (upstream)


def test_prompt_version_and_tag_reach_the_result():
    llm = ScriptedLLM([[report([1])]])
    res = run_case(llm, "fake", ToolBox(FakeStore(), "T-1"), "single", {**CFG, "prompt_version": "v2", "tag": "v2"})
    assert res.status == "ok" and res.tag == "v2"  # close with confidence 0.2: consistent, accepted
