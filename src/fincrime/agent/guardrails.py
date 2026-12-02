"""Deterministic checks run on every report before any LLM judge."""

from __future__ import annotations

import re

FORBIDDEN = [r"\bis laundering\b", r"\bis a criminal\b", r"\bguilty\b", r"\bcommitted fraud\b"]
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def forbidden_phrases(text: str) -> list[str]:
    """Accusatory wording: the report describes indicators, never guilt."""
    return [p for p in FORBIDDEN if re.search(p, text, flags=re.IGNORECASE)]


def untraced_numbers(text: str, tool_outputs: list[str]) -> list[str]:
    """Numbers in the report that appear in no tool output (possible invention)."""
    seen = set(NUMBER.findall(" ".join(tool_outputs)))
    return [n for n in NUMBER.findall(text) if n not in seen]
