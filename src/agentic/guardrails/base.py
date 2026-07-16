"""Guardrails layer — safety & policy checks on the way in and out.

Two pipelines run per request: `input` (before the model sees the prompt) and
`output` (before the response leaves). Each guardrail returns a verdict:
  allow  — pass through
  redact — pass through the modified_text instead
  block  — stop; the gate replaces the response with the fallback message
Every verdict is recorded in the trace and audit log.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field

from agentic.registry import Registry


class GuardrailVerdict(BaseModel):
    guardrail: str
    action: Literal["allow", "redact", "block", "flag"] = "allow"
    modified_text: str | None = None
    reason: str = ""
    details: dict[str, Any] = Field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.action != "block"


class GuardrailReport(BaseModel):
    stage: Literal["input", "output"]
    verdicts: list[GuardrailVerdict] = Field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return any(v.action == "block" for v in self.verdicts)

    @property
    def final_text(self) -> str | None:
        """Last redaction wins (guardrails run in order, each seeing the
        previous one's output)."""
        text = None
        for v in self.verdicts:
            if v.action == "redact" and v.modified_text is not None:
                text = v.modified_text
        return text


class Guardrail(ABC):
    name: str

    @abstractmethod
    async def check(self, text: str, context: dict[str, Any]) -> GuardrailVerdict:
        """`context` carries stage, retrieved docs, the original prompt, and a
        `judge` LLM provider when configured — enough for LLM-based checks."""


guardrail_registry: Registry[Guardrail] = Registry("guardrail")


async def run_pipeline(
    guardrails: list[Guardrail],
    text: str,
    stage: Literal["input", "output"],
    context: dict[str, Any] | None = None,
) -> tuple[str, GuardrailReport]:
    """Run guardrails sequentially, threading redactions through. Returns the
    (possibly modified) text and the full report."""
    report = GuardrailReport(stage=stage)
    current = text
    ctx = {"stage": stage, **(context or {})}
    for guardrail in guardrails:
        verdict = await guardrail.check(current, ctx)
        report.verdicts.append(verdict)
        if verdict.action == "redact" and verdict.modified_text is not None:
            current = verdict.modified_text
        if verdict.action == "block":
            break
    return current, report
