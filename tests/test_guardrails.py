"""Deterministic report checks (fincrime.agent.guardrails) and the report schema."""

from fincrime.agent.guardrails import forbidden_phrases, tipping_off, untraced_numbers, validate_report


def good_report(**over):
    r = {"alert_id": "T-1", "recommendation": "escalate", "confidence": 0.8, "typology": "FAN-IN",
         "indicators": ["many new payers in 72 h"], "evidence": [{"tx_id": 1, "observation": "the alerted payment"}],
         "summary": "Account A received funds from 12 new accounts in 72 hours and paid them out the same day.",
         "limitations": "No information after the alert time."}
    r.update(over)
    return r


def test_forbidden_phrases():
    assert forbidden_phrases("Consistent with a fan-out typology.") == []
    assert forbidden_phrases("The customer is laundering money.")


def test_tipping_off():
    assert tipping_off("We should contact the customer to ask about the payments.")
    assert tipping_off("Escalate to the senior investigator.") == []


def test_untraced_numbers():
    assert untraced_numbers("12 new counterparties in 24h", ["counterparties=12", "window=24h"]) == []
    assert untraced_numbers("15 new counterparties", ["counterparties=12"]) == ["15"]


def test_validate_report_accepts_a_good_report():
    rep, errors = validate_report(good_report(), "T-1", {1, 2})
    assert errors == [] and rep.recommendation == "escalate"


def test_validate_report_rejects_invented_citation_wrong_alert_and_schema():
    rep, errors = validate_report(good_report(evidence=[{"tx_id": 99, "observation": "made up payment"}]), "T-1", {1})
    assert rep is None and any(e.startswith("citations") for e in errors)
    _, errors = validate_report(good_report(), "T-2", {1})
    assert any("alert_id" in e for e in errors)
    _, errors = validate_report(good_report(confidence=1.7, typology="SMURFING"), "T-1", {1})
    assert len(errors) == 2 and all(e.startswith("schema") for e in errors)


def test_consistency_rule_of_prompt_v2():
    # v2: escalate if and only if confidence >= 0.5 ; v1 does not check it
    rep, errors = validate_report(good_report(confidence=0.3), "T-1", {1}, require_consistency=True)
    assert rep is None and errors[0].startswith("consistency")
    assert validate_report(good_report(confidence=0.3), "T-1", {1})[1] == []
    assert validate_report(good_report(recommendation="close", confidence=0.3), "T-1", {1}, True)[1] == []
