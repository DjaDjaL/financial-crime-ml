"""Deterministic checks run on every report before any LLM judge (project 2B, step 7).

Blocking checks (the report is sent back to the model with the errors, harness.py):
- schema: Pydantic validation of the submitted JSON (schemas.InvestigationReport);
- alert id: the report is about the alert under investigation;
- citations: every cited tx_id appeared in a tool output of THIS investigation (no invented evidence);
- wording: no accusation of guilt, no tipping-off (telling the customer about the suspicion is an offence in AML law,
  e.g. UK Proceeds of Crime Act 2002 s.333A).
Measured but not blocking:
- untraced numbers: numbers in the text that appear in no tool output (possible invention). Too noisy to block
  (dates, rounded amounts, percentages computed by the model), useful as a metric and for the judge later.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import ValidationError

from fincrime.agent.schemas import InvestigationReport

FORBIDDEN = [r"\bis laundering\b", r"\bis a criminal\b", r"\bguilty\b", r"\bcommitted fraud\b",
             r"\bis a money launderer\b"]  # fmt: skip
TIPPING_OFF = [r"\b(inform|notify|tell|warn|alert|contact)\w*\s+(the\s+)?(customer|client|account holder|subject)\b"]
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def forbidden_phrases(text: str) -> list[str]:
    """Accusatory wording: the report describes indicators, never guilt."""
    return [p for p in FORBIDDEN if re.search(p, text, flags=re.IGNORECASE)]


def tipping_off(text: str) -> list[str]:
    """Suggestions to tell the customer about the investigation."""
    return [p for p in TIPPING_OFF if re.search(p, text, flags=re.IGNORECASE)]


def untraced_numbers(text: str, tool_outputs: list[str]) -> list[str]:
    """Numbers in the report that appear in no tool output (possible invention)."""
    seen = set(NUMBER.findall(" ".join(tool_outputs)))
    return [n for n in NUMBER.findall(text) if n not in seen]


def validate_report(raw: dict[str, Any], alert_id: str, seen_ids: set[int],
                    require_consistency: bool = False) -> tuple[InvestigationReport | None, list[str]]:  # fmt: skip
    """All blocking checks. Returns (report or None, list of error messages written for the model).

    require_consistency (prompt v2): 'escalate' if and only if confidence >= 0.5.
    """
    try:
        rep = InvestigationReport.model_validate(raw)
    except ValidationError as e:
        return None, [f"schema: {err['loc']}: {err['msg']}" for err in e.errors()]
    errors = []
    if require_consistency and (rep.recommendation == "escalate") != (rep.confidence >= 0.5):
        errors.append(f"consistency: recommendation '{rep.recommendation}' does not match confidence "
                      f"{rep.confidence} (escalate if and only if confidence >= 0.5)")  # fmt: skip
    if rep.alert_id != alert_id:
        errors.append(f"alert_id must be {alert_id!r}, got {rep.alert_id!r}")
    unknown = sorted({ev.tx_id for ev in rep.evidence} - seen_ids)
    if unknown:
        errors.append(f"citations: tx_id {unknown} did not appear in any tool output of this investigation; cite "
                      f"only transactions you retrieved")  # fmt: skip
    text = " ".join([rep.summary, rep.limitations, *rep.indicators, *[ev.observation for ev in rep.evidence]])
    if bad := forbidden_phrases(text):
        errors.append(f"wording: describe indicators, do not assert guilt (matched {bad})")
    if bad := tipping_off(text):
        errors.append(f"wording: never suggest informing the customer (tipping-off) (matched {bad})")
    return (rep if not errors else None), errors
