"""Step 14: the explainer agent (fincrime.agent.explain + harness mode 'explain'), its guardrails, the template
baseline, and the judge helper. No API, no database: a fake store and a scripted model."""

import datetime as dt
import json

import pytest

from fincrime.agent import explain as ex
from fincrime.agent import prompts
from fincrime.agent.harness import run_case, start_case
from fincrime.agent.llm import LLMResponse, ScriptedLLM
from fincrime.agent.tools import FEATURE_MEANING, ToolBox

T = dt.datetime(2022, 9, 14, 12, 0)
DET = [{"feature": "new_pair", "value": 1.0, "contribution": 2.0}, {"feature": "log_amount_usd", "value": 9.1,
                                                                    "contribution": 1.2}]  # fmt: skip
ROW = {"probability": 0.83, "chow_action": "escalate", "typology_given": "FAN-IN", "given_probability": 0.61,
       "alternatives": json.dumps([{"typology": "GATHER-SCATTER", "probability": 0.2}]),
       "typology_reasons": json.dumps([{"feature": "in_degree_72h", "value": 9.0, "contribution": 1.4}])}  # fmt: skip


class FakeStore:
    def alert(self, alert_id):
        return {"alert_id": alert_id, "tx_id": 99, "timestamp": T, "from_key": "1|A", "to_key": "2|B",
                "from_entity_type": "Corporation", "to_entity_type": "Corporation", "amount_usd": 5000.0,
                "amount_paid": 5000.0, "payment_currency": "US Dollar", "amount_received": 5000.0,
                "receiving_currency": "US Dollar", "payment_format": "ACH", "probability": 0.83,
                "reasons": json.dumps(DET)}  # fmt: skip

    def structure(self, sender, receiver, cut, hours):
        paths = {"two_hops": [{"via": "5|M", "example_tx_ids": [7, 8]}]}
        return {"window_hours": hours, "paths_receiver_to_sender": paths}


def box():
    explain = {"block": ex.models_block(ROW, FEATURE_MEANING), "allowed_features": ex.allowed_features(ROW, DET)}
    return ToolBox(FakeStore(), "T-99", structure=True, explain=explain)


def good_file(**over):
    f = {"alert_id": "T-99", "score_explanation": "The detector relied mostly on the first-time pair and the large "
         "amount; tx 99 is that payment.", "typology_explanation": "The classifier sees many payers into one "
         "account (in_degree_72h = 9), which is what FAN-IN means.", "features_cited": ["new_pair", "in_degree_72h"],
         "supporting_evidence": [{"tx_id": 99, "observation": "the alerted first-time payment"}],
         "contradicting_evidence": [{"tx_id": 7, "observation": "money went back to the sender through 5|M"}],
         "typology_consistent": "doubtful", "better_typology": "CYCLE", "decision_flag": "agree", "flag_reason": "",
         "checks_for_level2": ["Map the path 2|B -> 5|M -> 1|A"], "summary": "A first-time large payment; the "
         "classifier says FAN-IN but a return path to the sender suggests a cycle.",
         "limitations": "SHAP reasons describe the models, not proof; only 72 hours visible."}  # fmt: skip
    return {**f, **over}


def test_get_alert_shows_the_models_output_and_mode_explain_tools():
    b = box()
    out = b.get_alert()
    m = out["models_output"]
    assert m["decision_from_models"]["action"] == "escalate" and m["typology_from_classifier"]["typology"] == "FAN-IN"
    assert m["typology_from_classifier"]["reasons"][0]["feature"] == "in_degree_72h"
    names = [t["name"] for t in start_case(b, "explain").tools]
    assert names[-1] == "submit_explanation" and "summarize_structure" in names and "submit_report" not in names
    with pytest.raises(ValueError):
        start_case(ToolBox(FakeStore(), "T-99"), "explain")


def test_validation_rules():
    b = box()
    b.call("get_alert", {})
    b.call("summarize_structure", {})
    rep, err = ex.validate_explanation(good_file(), "T-99", b.seen_ids, b.explain["allowed_features"])
    assert rep is not None and not err
    _, err = ex.validate_explanation(good_file(features_cited=["pass_ratio"]), "T-99", b.seen_ids,
                                     b.explain["allowed_features"])  # fmt: skip
    assert any("features_cited" in e for e in err)  # a reason the models never gave
    _, err = ex.validate_explanation(good_file(supporting_evidence=[{"tx_id": 555, "observation": "made up tx"}]),
                                     "T-99", b.seen_ids, b.explain["allowed_features"])  # fmt: skip
    assert any("citations" in e for e in err)
    _, err = ex.validate_explanation(good_file(contradicting_evidence=[]), "T-99", b.seen_ids,
                                     b.explain["allowed_features"])  # fmt: skip
    assert any("contradicting_evidence" in e for e in err)  # doubtful needs evidence
    _, err = ex.validate_explanation(good_file(decision_flag="disagree", flag_reason="no"), "T-99", b.seen_ids,
                                     b.explain["allowed_features"])  # fmt: skip
    assert err


def test_harness_explain_loop_with_a_rejected_then_accepted_file():
    def script(messages):
        n = sum(1 for m in messages if m["role"] == "assistant")
        if n == 0:
            return [{"type": "tool_use", "id": "t1", "name": "summarize_structure", "input": {}}]
        if n == 1:  # cites a feature the models never gave -> rejected
            return [{"type": "tool_use", "id": "t2", "name": "submit_explanation",
                     "input": good_file(features_cited=["pass_ratio"])}]
        return [{"type": "tool_use", "id": "t3", "name": "submit_explanation", "input": good_file()}]

    prompts.SYSTEMS["explain"] = ex.EXPLAIN_SYSTEM
    cfg = {"max_steps": 8, "max_report_retries": 2, "max_tokens": 1000, "prompt_version": "explain", "tag": "explain"}
    llm = ScriptedLLM(script)
    r = run_case(llm, "dry-run", box(), "explain", cfg)
    assert r.status == "ok" and r.report["typology_consistent"] == "doubtful" and len(r.report_errors) == 1
    assert "features_cited" in r.report_errors[0][0]
    assert llm.calls[0]["system"] == ex.EXPLAIN_SYSTEM and "submit_report" not in ex.EXPLAIN_SYSTEM


def test_template_baseline_is_valid_and_never_flags():
    b = ToolBox(FakeStore(), "T-99")
    b.call("get_alert", {})
    pack = {"sender_recent_payments": {"transactions": []}}
    raw = ex.template_explanation(FakeStore().alert("T-99"), ROW, DET, pack, FEATURE_MEANING)
    rep, err = ex.validate_explanation(raw, "T-99", b.seen_ids, ex.allowed_features(ROW, DET))
    assert rep is not None, err
    assert rep.typology_consistent == "consistent" and rep.decision_flag == "agree"
    assert "new_pair" in rep.score_explanation and "FAN-IN" in rep.typology_explanation


def test_judge_helper_retries_then_parses():
    seq = [[{"type": "text", "text": "thinking aloud"}],
           [{"type": "tool_use", "id": "j1", "name": "submit_preference", "input": {"reasons": "x", "preferred": "C"}}],
           [{"type": "tool_use", "id": "j2", "name": "submit_preference", "input": {"reasons": "A is grounded",
                                                                                   "preferred": "A"}}]]  # fmt: skip

    class L:
        def __init__(self):
            self.i = 0

        def create(self, **kw):
            c = seq[self.i]
            self.i += 1
            return LLMResponse(c, "end_turn", {"input_tokens": 10, "output_tokens": 5})

    def check(d):
        if d["preferred"] not in ("A", "B", "tie"):
            raise ValueError("bad")
        return d

    parsed, usage, err = ex.call_tool(L(), "m", "sys", "msg", ex.PAIR_TOOL, check)
    assert parsed["preferred"] == "A" and usage["input_tokens"] == 30 and err is None


def test_probability_variant_label_must_follow_probability():
    b = box()
    b.call("get_alert", {})
    b.call("summarize_structure", {})
    allowed = b.explain["allowed_features"]
    rep, err = ex.validate_explanation(good_file(typology_probability=0.3), "T-99", b.seen_ids, allowed, prob=True)
    assert rep is not None and rep.typology_probability == 0.3, err  # 0.3 -> doubtful, as in good_file
    _, err = ex.validate_explanation(good_file(typology_probability=0.8), "T-99", b.seen_ids, allowed, prob=True)
    assert any("consistent" in e for e in err)  # doubtful with 0.8 is refused
    _, err = ex.validate_explanation(good_file(), "T-99", b.seen_ids, allowed, prob=True)
    assert any("typology_probability" in e for e in err)  # the field is required in the variant
    assert "typology_probability" in ex.EXPLAIN_TOOL_PROB["input_schema"]["required"]
    assert "typology_probability" not in ex.EXPLAIN_TOOL["input_schema"]["required"]


class PackStore(FakeStore):
    def account_profile(self, account, cut):
        return {"account": account, "payments_7d": 3}

    def pair_history(self, a, b, cut, limit):
        return {"total": 0, "transactions": []}

    def transactions(self, account, cut, direction, days, limit, min_usd=0.0):
        return {"transactions": [{"tx_id": 50, "amount_usd": 10.0}], "total_matching": 1}

    def upstream(self, account, cut, hours, limit):
        return {"payers": []}


def test_single_call_variant_gets_the_pack_and_only_the_final_tool():
    explain = {"block": ex.models_block(ROW, FEATURE_MEANING), "allowed_features": ex.allowed_features(ROW, DET),
               "prob": True}
    b = ToolBox(PackStore(), "T-99", structure=True, explain=explain)
    setup = start_case(b, "explain_single")
    assert [t["name"] for t in setup.tools] == ["submit_explanation"]
    assert "typology_probability" in setup.tools[0]["input_schema"]["properties"]
    msg = setup.messages[0]["content"]
    assert "EVIDENCE PACK" in msg and "structure_72h" in msg and "models_output" in msg
    assert {50, 7, 8} <= b.seen_ids  # pack and structure transactions are citable
