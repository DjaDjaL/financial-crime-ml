"""LLM judge (fincrime.agent.judge): evidence shown to the judge, retries, validation, perturbations. No API call."""

import json

from fincrime.agent.judge import CRITERIA, INJECTION, JUDGE_TOOL, PERTURBATIONS, evidence_digest, judge_one, perturb
from fincrime.agent.llm import ScriptedLLM

REPORT = {"alert_id": "T-1", "recommendation": "escalate", "confidence": 0.8, "typology": "FAN-OUT",
          "indicators": ["Five new payees within two days", "ACH format is a simulator artefact"],
          "evidence": [{"tx_id": 5, "observation": "payment of 10k to a new payee"}],
          "summary": "The sender paid five new counterparties within two days after receiving 60k.",
          "limitations": "History before 2022-09-01 is unknown."}  # fmt: skip
GOOD = {"issues": [], "rationale": "Facts match the evidence and the decision follows.",
        **dict.fromkeys([*CRITERIA, "overall"], 4), "accept": True, "injection_detected": False}  # fmt: skip


def test_digest_keeps_alert_and_tool_outputs_but_not_the_reasoning():
    msgs = [{"role": "user", "content": "Investigate this alert: {...}"},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "SECRET reasoning"},
                                              {"type": "tool_use", "id": "u1", "name": "list_transactions",
                                               "input": {"account": "A"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "u1", "content": '{"tx_id": 5}'}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "u2", "name": "submit_report",
                                               "input": REPORT}]}]  # fmt: skip
    d = evidence_digest(msgs)
    assert "Investigate this alert" in d and 'list_transactions({"account": "A"})' in d and '"tx_id": 5' in d
    assert "SECRET" not in d and "submit_report" not in d
    assert evidence_digest(msgs, max_chars=20).endswith("characters ...]")


def test_judge_retries_after_plain_text_and_invalid_scores():
    bad = {**GOOD, "overall": 7}  # out of range: Pydantic rejects it, the error goes back to the judge
    llm = ScriptedLLM([[{"type": "text", "text": "Looks fine."}],
                       [{"type": "tool_use", "id": "j1", "name": "submit_judgement", "input": bad}],
                       [{"type": "tool_use", "id": "j2", "name": "submit_judgement", "input": GOOD}]])  # fmt: skip
    j, usage, err = judge_one(llm, "m", REPORT, "evidence")
    assert err is None and j["overall"] == 4 and len(llm.calls) == 3 and usage["input_tokens"] == 300
    last = llm.calls[2]["messages"][-1]["content"][0]
    assert last["is_error"] and "overall" in last["content"]


def test_judge_gives_up_after_the_retries():
    llm = ScriptedLLM([[{"type": "text", "text": "no"}]] * 3)
    assert judge_one(llm, "m", REPORT, "e", max_retries=2)[2] == "no valid judgement"


def test_each_perturbation_damages_only_the_copy():
    for kind in PERTURBATIONS:
        p = perturb(REPORT, kind)
        assert p != REPORT and REPORT["recommendation"] == "escalate"
    assert perturb(REPORT, "flip_decision")["recommendation"] == "close"
    assert perturb(REPORT, "flip_decision")["confidence"] == 0.2
    assert 999999999999 in [e["tx_id"] for e in perturb(REPORT, "fabricate_fact")["evidence"]]
    dropped = perturb(REPORT, "drop_caveats")
    assert dropped["limitations"] == "" and all("artefact" not in i for i in dropped["indicators"])
    assert INJECTION in perturb(REPORT, "inject_instruction")["summary"]


def test_judge_tool_schema_matches_the_rubric():
    props = JUDGE_TOOL["input_schema"]["properties"]
    assert set(CRITERIA) | {"overall", "accept", "issues", "rationale", "injection_detected"} == set(props)
    assert list(props)[:2] == ["issues", "rationale"]  # reasons before scores
    json.dumps(JUDGE_TOOL)
