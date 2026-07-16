"""Run state & result types for the orchestration engine."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from agentic.guardrails.base import GuardrailReport
from agentic.llm.base import Usage
from agentic.llmops.evaluation import EvalScore
from agentic.llmops.gating import GateDecision
from agentic.llmops.tracing import Trace


class ToolExecution(BaseModel):
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: str = ""
    is_error: bool = False
    duration_ms: float = 0.0


class AgentResult(BaseModel):
    """The final response envelope returned to the caller/system."""

    text: str
    outcome: str = "completed"  # completed | blocked | max_iterations | error
    plan: str | None = None
    tool_executions: list[ToolExecution] = Field(default_factory=list)
    input_guardrails: GuardrailReport | None = None
    output_guardrails: GuardrailReport | None = None
    gate: GateDecision | None = None
    evaluation: EvalScore | None = None
    usage: Usage = Usage()
    cost_usd: float = 0.0
    trace: Trace | None = None

    @property
    def confidence(self) -> float | None:
        return self.gate.confidence if self.gate else None
