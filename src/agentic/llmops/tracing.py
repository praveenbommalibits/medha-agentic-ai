"""Observability & tracing — end-to-end traces with token usage, latency, cost.

Every run produces one Trace containing nested Spans (plan, reason, act,
guardrails, evaluation...). Exporters:
  console — human-readable summary to stdout
  jsonl   — append to $AGENTIC_DATA_DIR/traces.jsonl (grep/ship-friendly)
  otlp    — OpenTelemetry (spans mirrored to any OTLP collector), optional dep
  none    — disabled
"""

from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from pydantic import BaseModel, Field


class Span(BaseModel):
    span_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str
    started_at: float = 0.0
    duration_ms: float = 0.0
    attributes: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    children: list["Span"] = Field(default_factory=list)


class Trace(BaseModel):
    trace_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    agent: str = ""
    agent_version: str = ""
    request_id: str = ""
    session_id: str = ""
    tenant_id: str | None = None
    started_at: float = 0.0
    duration_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    cost_usd: float = 0.0
    outcome: str = "completed"
    spans: list[Span] = Field(default_factory=list)


class Tracer:
    def __init__(self, exporter: str = "jsonl", data_dir: str | Path = ".agentic") -> None:
        self.exporter = exporter
        self.data_dir = Path(data_dir)
        self._otel_tracer = None
        if exporter == "otlp":
            self._init_otel()

    def _init_otel(self) -> None:  # pragma: no cover — needs a collector
        try:
            from opentelemetry import trace as otel_trace
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor

            provider = TracerProvider()
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
            otel_trace.set_tracer_provider(provider)
            self._otel_tracer = otel_trace.get_tracer("agentic")
        except ImportError as e:
            raise ImportError(
                "OTLP export needs the otel extras: pip install 'agentic-ai-prod[otel]'"
            ) from e

    def start_trace(self, **attrs: Any) -> Trace:
        return Trace(started_at=time.time(), **attrs)

    @contextmanager
    def span(self, trace_or_span: Trace | Span, name: str, **attributes: Any) -> Iterator[Span]:
        span = Span(name=name, started_at=time.time(), attributes=attributes)
        parent_list = trace_or_span.spans if isinstance(trace_or_span, Trace) else trace_or_span.children
        parent_list.append(span)
        try:
            yield span
        except Exception as exc:
            span.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            span.duration_ms = (time.time() - span.started_at) * 1000

    def finish(self, trace: Trace) -> None:
        trace.duration_ms = (time.time() - trace.started_at) * 1000
        if self.exporter == "none":
            return
        if self.exporter == "console":
            print(
                f"[trace {trace.trace_id[:8]}] agent={trace.agent} outcome={trace.outcome} "
                f"llm_calls={trace.llm_calls} tokens={trace.input_tokens}/{trace.output_tokens} "
                f"cost=${trace.cost_usd:.6f} duration={trace.duration_ms:.0f}ms "
                f"spans={[s.name for s in trace.spans]}"
            )
            return
        if self.exporter == "jsonl":
            self.data_dir.mkdir(parents=True, exist_ok=True)
            with open(self.data_dir / "traces.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(trace.model_dump(), default=str) + "\n")
            return
        if self.exporter == "otlp" and self._otel_tracer is not None:  # pragma: no cover
            self._export_otel(trace)

    def _export_otel(self, trace: Trace) -> None:  # pragma: no cover
        with self._otel_tracer.start_as_current_span(f"agent:{trace.agent}") as root:
            root.set_attribute("agentic.trace_id", trace.trace_id)
            root.set_attribute("agentic.outcome", trace.outcome)
            root.set_attribute("agentic.cost_usd", trace.cost_usd)
            root.set_attribute("agentic.tokens.input", trace.input_tokens)
            root.set_attribute("agentic.tokens.output", trace.output_tokens)
