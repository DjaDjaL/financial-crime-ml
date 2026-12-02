"""Structured outputs for the investigation report."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Claim(BaseModel):
    text: str
    evidence_id: str = Field(description="id of the tool output supporting the claim")


class InvestigationReport(BaseModel):
    alert_id: str
    summary: str
    indicators: list[Claim]
    typologies: list[str]
    recommendation: Literal["escalate", "close", "insufficient_evidence"]
    confidence: Literal["low", "medium", "high"]
