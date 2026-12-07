"""Structured output of an investigation: the report the agent must submit (project 2B, step 7).

Two views of the same contract:
- `InvestigationReport` (Pydantic): the full validation, with lengths and ranges, run by OUR code on what the model
  submitted. A failed validation is sent back to the model with the error messages (harness.py).
- `REPORT_TOOL` (JSON Schema, hand-written): the `submit_report` tool given to the model, with `strict: true` so the
  API guarantees the input matches the schema (types, enums, required keys). Strict schemas accept a reduced set of
  JSON-Schema keywords, so the length / range checks live in Pydantic only.

Why a tool and not free text: the report is parsed and scored automatically (verdict, typology, cited transactions);
a tool call is a JSON object by construction. Claude Sonnet 5.5 refuses forced tool use (tool_choice "any" / "tool",
400 error, platform docs "Define tools"), so the tool is offered with tool_choice "auto" and the prompt asks for it.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# The eight AMLworld laundering patterns (Altman et al., 2023), spelled as in the patterns file, + two exits.
TYPOLOGIES = ["FAN-OUT", "FAN-IN", "GATHER-SCATTER", "SCATTER-GATHER", "CYCLE", "RANDOM", "BIPARTITE", "STACK",
              "NONE", "OTHER"]  # fmt: skip
Typology = Literal["FAN-OUT", "FAN-IN", "GATHER-SCATTER", "SCATTER-GATHER", "CYCLE", "RANDOM", "BIPARTITE",
                   "STACK", "NONE", "OTHER"]  # fmt: skip


class Evidence(BaseModel):
    tx_id: int = Field(description="id of a transaction that appeared in a tool output")
    observation: str = Field(min_length=5, max_length=400, description="what this transaction shows")


class InvestigationReport(BaseModel):
    alert_id: str
    recommendation: Literal["escalate", "close"]
    confidence: float = Field(ge=0.0, le=1.0, description="probability that escalation is the right call")
    typology: Typology
    indicators: list[str] = Field(min_length=1, max_length=8)
    evidence: list[Evidence] = Field(min_length=1, max_length=12)
    summary: str = Field(min_length=50, max_length=2500, description="draft narrative for the case file")
    limitations: str = Field(max_length=800, description="what could not be checked and why")


REPORT_TOOL = {
    "name": "submit_report",
    "description": (
        "Submit the final investigation report for the alert. Call it exactly once, at the end, after investigating "
        "with the other tools. recommendation: 'escalate' sends the case to a senior investigator (possible "
        "suspicious activity report); 'close' ends it as explained activity. confidence: your probability (0 to 1) "
        "that escalation is the right decision. typology: the AMLworld pattern the activity is most consistent "
        "with, NONE if no pattern, OTHER if suspicious but none of the listed patterns. evidence: 1 to 12 "
        "transactions, each identified by a tx_id that appeared in a tool output of THIS investigation, with what "
        "it shows. summary: a factual narrative (who, what, when, how much, why it matters), describing indicators, "
        "never asserting guilt. limitations: what you could not verify."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "alert_id": {"type": "string"},
            "recommendation": {"type": "string", "enum": ["escalate", "close"]},
            "confidence": {"type": "number"},
            "typology": {"type": "string", "enum": TYPOLOGIES},
            "indicators": {"type": "array", "items": {"type": "string"}},
            "evidence": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"tx_id": {"type": "integer"}, "observation": {"type": "string"}},
                    "required": ["tx_id", "observation"],
                    "additionalProperties": False,
                },
            },
            "summary": {"type": "string"},
            "limitations": {"type": "string"},
        },
        "required": ["alert_id", "recommendation", "confidence", "typology", "indicators", "evidence", "summary",
                     "limitations"],  # fmt: skip
        "additionalProperties": False,
    },
}
