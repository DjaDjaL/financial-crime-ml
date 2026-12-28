"""One small interface for every language model the project will use (project 2B, step 7 onwards).

Why an interface: the same harness must later drive Claude (teacher, judge), and a small local model (student, after
SFT / DPO / RL, quantised). The harness only needs `create(...) -> LLMResponse` with content blocks in the Anthropic
Messages format (text, thinking, tool_use); a local model will get an adapter that converts to and from this format.

- `AnthropicLLM`: the official SDK (`anthropic` >= 1.0). The API key is read by the SDK from the ANTHROPIC_API_KEY
  environment variable; it never appears in code, config or logs. `max_retries` lets the SDK retry rate limits and
  overloads with exponential backoff. The system prompt carries `cache_control`: the tools + system prefix (identical
  for every call) is cached, so repeated calls pay ~10 % of the input price for it (platform docs, prompt caching).
  No temperature: SDK 1.0 removed temperature / top_p / top_k from the Messages methods.
- `ScriptedLLM`: replays prepared responses, for tests without network or cost.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class LLMResponse:
    content: list[dict[str, Any]]  # blocks: {"type": "text"|"thinking"|"tool_use", ...}
    stop_reason: str
    usage: dict[str, int] = field(default_factory=dict)  # input_tokens, output_tokens, cache_read_input_tokens, ...
    seconds: float = 0.0
    stop_details: dict[str, Any] | None = None  # step 17: on stop_reason "refusal", the API says why (category, ...)


class LLM(Protocol):
    def create(self, *, model: str, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
               max_tokens: int) -> LLMResponse: ...  # fmt: skip


class AnthropicLLM:
    def __init__(self, max_retries: int = 6) -> None:
        import anthropic

        self.client = anthropic.Anthropic(max_retries=max_retries)

    def create(self, *, model: str, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
               max_tokens: int) -> LLMResponse:  # fmt: skip
        t0 = time.time()
        resp = self.client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            tools=tools,
            messages=messages,
        )
        # model_dump turns SDK objects into plain dicts; exclude_none drops empty optional fields. Thinking blocks
        # keep their signature: they must be sent back unchanged in the next request of the same conversation.
        content = [b.model_dump(exclude_none=True) for b in resp.content]
        u = resp.usage
        usage = {k: int(getattr(u, k, 0) or 0) for k in ("input_tokens", "output_tokens",
                                                       "cache_read_input_tokens", "cache_creation_input_tokens")}
        details = getattr(resp, "stop_details", None)  # step 17: present on refusals (newer API versions)
        if details is not None and hasattr(details, "model_dump"):
            details = details.model_dump(exclude_none=True)
        return LLMResponse(content, str(resp.stop_reason), usage, time.time() - t0,
                           details if isinstance(details, dict) else None)


class ScriptedLLM:
    """Test double: each call returns the next response produced by `script(messages)` or taken from a list."""

    def __init__(self, script: list[list[dict[str, Any]]] | Callable[[list[dict[str, Any]]], list[dict[str, Any]]]):
        self.script, self.calls = script, []

    def create(self, *, model: str, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
               max_tokens: int) -> LLMResponse:  # fmt: skip
        self.calls.append({"model": model, "system": system, "messages": [dict(m) for m in messages],
                           "tools": [t["name"] for t in tools]})
        content = self.script(messages) if callable(self.script) else self.script[len(self.calls) - 1]
        if content == [{"type": "refusal"}]:  # test double for an API refusal (step 17)
            return LLMResponse([], "refusal", {"input_tokens": 100, "output_tokens": 0}, 0.0, {"category": "test"})
        stop = "tool_use" if any(b["type"] == "tool_use" for b in content) else "end_turn"
        return LLMResponse(content, stop, {"input_tokens": 100, "output_tokens": 20})
