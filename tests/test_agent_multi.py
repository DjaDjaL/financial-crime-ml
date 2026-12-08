"""Maker-checker (fincrime.agent.multi_agent): the reviewer agent checks, challenges, and the investigator revises.
Scripted model, no API. Runs where langgraph is installed (uv --extra agent)."""

import datetime as dt
import json

import pytest

pytest.importorskip("langgraph")

from fincrime.agent.llm import ScriptedLLM  # noqa: E402
from fincrime.agent.multi_agent import REVIEWER_SYSTEM, ReviewVerdict, run_case_maker_checker  # noqa: E402
from fincrime.agent.tools import ToolBox  # noqa: E402

CFG = {"max_steps": 3, "max_report_retries": 2, "max_tokens": 100, "prompt_version": "v2", "max_review_rounds": 2,
       "reviewer_max_steps": 2, "revision_max_steps": 2}  # fmt: skip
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


def tool(name, args, i="t"):
    return {"type": "tool_use", "id": i, "name": name, "input": args}


def report(rec, conf):
    return tool("submit_report", {
        "alert_id": "T-1", "recommendation": rec, "confidence": conf, "typology": "NONE",
        "indicators": ["first payment between the two accounts"],
        "evidence": [{"tx_id": 10, "observation": "a payment seen in the tools"}, {"tx_id": 1, "observation": "alert"}],
        "summary": "The receiver forwarded a similar amount shortly after; the relationship is new and large.",
        "limitations": "History before the data start is unknown."}, "r")  # fmt: skip


def review(verdict, rec, conf, objections=("tx 11 left the receiver an hour later and is not mentioned",)):
    return tool("submit_review", {"verdict": verdict, "objections": list(objections), "recommended_decision": rec,
                                  "confidence": conf, "rationale": "Checked the outflows against the report."},
                "v")  # fmt: skip


LOOK = tool("list_transactions", {"account": "2|B", "direction": "sent"}, "l")


def test_challenge_then_revision_then_accept():
    llm = ScriptedLLM([[LOOK], [report("close", 0.3)],            # investigator: look, close
                       [LOOK], [review("challenge", "escalate", 0.7)],  # reviewer: look, challenge
                       [report("escalate", 0.7)],                  # investigator revises
                       [review("accept", "escalate", 0.7, ())]])   # reviewer accepts  # fmt: skip
    res = run_case_maker_checker(llm, "fake", ToolBox(FakeStore(), "T-1"), "agent", CFG)
    assert res.status == "ok" and res.report["recommendation"] == "escalate"
    log = res.review
    assert log["outcome"] == "accepted" and [r["verdict"] for r in log["reviews"]] == ["challenge", "accept"]
    assert [r["recommendation"] for r in log["reports"]] == ["close", "escalate"]
    assert [c["system"] == REVIEWER_SYSTEM for c in llm.calls] == [False, False, True, True, False, True]
    feedback = json.dumps(res.messages)
    assert "CHALLENGED" in feedback and "tx 11 left the receiver" in feedback  # objections reached the maker
    assert "SECRET" not in json.dumps(log["messages"]) and res.usage["input_tokens"] == 600  # both agents counted


def test_disagreement_after_the_last_round():
    cfg = {**CFG, "max_review_rounds": 1}
    llm = ScriptedLLM([[LOOK], [report("close", 0.3)], [review("challenge", "escalate", 0.7)],
                       [report("close", 0.4)], [review("challenge", "escalate", 0.8)]])  # fmt: skip
    res = run_case_maker_checker(llm, "fake", ToolBox(FakeStore(), "T-1"), "agent", cfg)
    assert res.review["outcome"] == "disagreement" and res.report["recommendation"] == "close"
    assert len(llm.calls) == 5


def test_invalid_review_is_sent_back():
    llm = ScriptedLLM([[LOOK], [report("close", 0.3)],
                       [review("challenge", "close", 0.2, ())],  # a challenge without objection -> rejected
                       [review("accept", "close", 0.2, ())]])  # fmt: skip
    res = run_case_maker_checker(llm, "fake", ToolBox(FakeStore(), "T-1"), "agent", CFG)
    assert res.review["outcome"] == "accepted" and len(res.review["reviewer_errors"]) == 1
    with pytest.raises(ValueError):
        ReviewVerdict(verdict="accept", objections=[], recommended_decision="escalate", confidence=0.3,
                      rationale="inconsistent decision and confidence")  # fmt: skip
