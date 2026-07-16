"""Gating — the serve/refuse decision (quality & safety gates, canary checks).

Consumes guardrail reports and the confidence score; a failing response is
replaced with the configured fallback message instead of being served. The
same GateDecision structure feeds release pipelines: run the offline eval
harness, gate the deploy on aggregate scores.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from agentic.config.schema import GatingConfig
from agentic.guardrails.base import GuardrailReport


class GateDecision(BaseModel):
    passed: bool = True
    reasons: list[str] = Field(default_factory=list)
    confidence: float | None = None


def evaluate_gate(
    config: GatingConfig,
    input_report: GuardrailReport | None,
    output_report: GuardrailReport | None,
) -> GateDecision:
    decision = GateDecision()

    for report in (input_report, output_report):
        if report and report.blocked and config.block_on_guardrail_failure:
            decision.passed = False
            blocked_by = [v.guardrail for v in report.verdicts if v.action == "block"]
            decision.reasons.append(f"{report.stage} guardrail block: {', '.join(blocked_by)}")

    if output_report:
        for verdict in output_report.verdicts:
            if verdict.guardrail == "confidence":
                decision.confidence = float(verdict.details.get("confidence", 1.0))
                if config.min_confidence > 0 and decision.confidence < config.min_confidence:
                    decision.passed = False
                    decision.reasons.append(
                        f"confidence {decision.confidence:.2f} below gate {config.min_confidence:.2f}"
                    )

    return decision
