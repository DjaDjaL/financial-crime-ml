from fincrime.agent.guardrails import forbidden_phrases, untraced_numbers
from fincrime.agent.schemas import InvestigationReport


def test_forbidden_phrases():
    assert forbidden_phrases("Consistent with a fan-out typology.") == []
    assert forbidden_phrases("The customer is laundering money.")


def test_untraced_numbers():
    assert untraced_numbers("12 new counterparties in 24h", ["counterparties=12", "window=24h"]) == []
    assert untraced_numbers("15 new counterparties", ["counterparties=12"]) == ["15"]


def test_schema():
    r = InvestigationReport(
        alert_id="A1", summary="s", indicators=[], typologies=["fan-out"], recommendation="escalate", confidence="low"
    )
    assert r.recommendation == "escalate"
