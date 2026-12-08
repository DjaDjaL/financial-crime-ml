"""Tracing of agent runs in Langfuse (project 2B, step 8). Off by default; never allowed to break a run.

What tracing is: a structured record of everything an agent did, as a tree. One TRACE per investigation; inside it,
one GENERATION per model call (model, tokens, output) and one TOOL observation per tool call (arguments, result),
plus the guardrail verdicts. Langfuse is an open-source platform that stores and displays these trees, with costs,
latencies, filters and SCORES attached to traces (here: was the decision right?). It is built on OpenTelemetry, the
standard for traces in software (Officiel, Langfuse docs).

Why not just our jsonl files: they hold the same content, but Langfuse lets you open one investigation and see the
timeline, compare runs side by side, filter "all wrong closes", and follow cost and latency over time; that is
what a team uses in production (the "observability" pillar).

Design
- `NoTracer`: same methods, does nothing. Used unless --trace is given AND the three Langfuse variables are set
  (LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL), like the Anthropic key: in the environment, never
  in the code.
- `LangfuseTracer`: thin wrapper over the official SDK (`langfuse` >= 4: get_client, start_as_current_observation,
  update, create_score, flush). Every call is wrapped: if the SDK raises (version change, network), tracing is
  switched off with one warning and the investigation goes on. Observability must never change the result.
"""

from __future__ import annotations

import contextlib
import os
import threading
from collections.abc import Iterator
from typing import Any

ENV_KEYS = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL")


class _Null:
    trace_id: str | None = None

    def update(self, **_: Any) -> None:
        return None


class NoTracer:
    enabled = False

    @contextlib.contextmanager
    def case(self, alert_id: str, model: str, mode: str, tag: str, engine: str) -> Iterator[_Null]:
        yield _Null()

    @contextlib.contextmanager
    def generation(self, model: str, n: int) -> Iterator[_Null]:
        yield _Null()

    @contextlib.contextmanager
    def tool(self, name: str, args: dict[str, Any]) -> Iterator[_Null]:
        yield _Null()

    def event(self, name: str, data: dict[str, Any]) -> None:
        return None

    def score(self, trace_id: str | None, name: str, value: float, comment: str | None = None) -> None:
        return None

    def flush(self) -> None:
        return None


class _Obs:
    """Adapter: our update(output=..., usage=..., error=..., status=...) -> the SDK's update(...)."""

    def __init__(self, tracer: LangfuseTracer, obs: Any) -> None:
        self.tracer, self.obs = tracer, obs
        self.trace_id = getattr(obs, "trace_id", None)

    def update(self, output: Any = None, usage: dict[str, int] | None = None, error: bool | None = None,
               status: str | None = None) -> None:  # fmt: skip
        kw: dict[str, Any] = {"output": output}
        if usage:
            kw["usage_details"] = {"input": usage.get("input_tokens", 0), "output": usage.get("output_tokens", 0),
                                   "cache_read_input_tokens": usage.get("cache_read_input_tokens", 0)}  # fmt: skip
        if error:
            kw["level"] = "ERROR"
        if status:
            kw["metadata"] = {"status": status}
        self.tracer._safe(lambda: self.obs.update(**kw))


class LangfuseTracer(NoTracer):
    enabled = True

    def __init__(self) -> None:
        from langfuse import get_client

        self.client = get_client()
        self._lock = threading.Lock()
        self._warned = False
        if not self.client.auth_check():
            raise RuntimeError("Langfuse authentication failed: check the three LANGFUSE_* variables")

    def _safe(self, fn):  # noqa: ANN001, ANN202
        if not self.enabled:
            return None
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - tracing must never break an investigation
            with self._lock:
                if not self._warned:
                    print(f"[tracing] disabled after an SDK error: {type(e).__name__}: {e}")
                    self._warned = True
                self.enabled = False
            return None

    @contextlib.contextmanager
    def _observe(self, as_type: str, name: str, **kw: Any) -> Iterator[Any]:
        def start():  # noqa: ANN202
            try:
                return self.client.start_as_current_observation(as_type=as_type, name=name, **kw)
            except (TypeError, ValueError):  # observation type unknown to this SDK version: plain span
                plain = {k: v for k, v in kw.items() if k in ("input", "metadata")}
                return self.client.start_as_current_observation(as_type="span", name=name, **plain)

        cm = self._safe(start)
        if cm is None:
            yield _Null()
            return
        obs = self._safe(cm.__enter__)
        try:
            yield _Obs(self, obs) if obs is not None else _Null()
        finally:
            if obs is not None:
                self._safe(lambda: cm.__exit__(None, None, None))

    @contextlib.contextmanager
    def case(self, alert_id: str, model: str, mode: str, tag: str, engine: str) -> Iterator[Any]:
        with self._observe("agent", f"investigate {alert_id}", input={"alert_id": alert_id},
                           metadata={"model": model, "mode": mode, "tag": tag, "engine": engine}) as obs:  # fmt: skip
            yield obs

    @contextlib.contextmanager
    def generation(self, model: str, n: int) -> Iterator[Any]:
        with self._observe("generation", f"llm call {n}", model=model) as obs:
            yield obs

    @contextlib.contextmanager
    def tool(self, name: str, args: dict[str, Any]) -> Iterator[Any]:
        with self._observe("tool", name, input=args) as obs:
            yield obs

    def event(self, name: str, data: dict[str, Any]) -> None:
        with self._observe("guardrail", name, input=data):
            pass

    def score(self, trace_id: str | None, name: str, value: float, comment: str | None = None) -> None:
        if trace_id:
            self._safe(lambda: self.client.create_score(name=name, value=value, trace_id=trace_id, comment=comment))

    def flush(self) -> None:
        self._safe(self.client.flush)


def make_tracer(want: bool) -> NoTracer:
    """LangfuseTracer if asked and configured, else NoTracer (with the reason printed)."""
    if not want:
        return NoTracer()
    missing = [k for k in ENV_KEYS if not os.environ.get(k)]
    if missing:
        print(f"[tracing] off: missing environment variables {missing}")
        return NoTracer()
    try:
        return LangfuseTracer()
    except Exception as e:  # noqa: BLE001
        print(f"[tracing] off: {type(e).__name__}: {e}")
        return NoTracer()


Tracer = NoTracer  # the type both tracers share
