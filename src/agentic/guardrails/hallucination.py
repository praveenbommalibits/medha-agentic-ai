"""Hallucination / grounding check (output stage).

Uses the judge model to verify the answer is supported by the retrieved
context (RAG grounding). Only meaningful when a vector store is enabled and a
judge is configured; silently allows otherwise. `action: flag` (default)
records ungrounded answers for review; `action: block` refuses them.
"""

from __future__ import annotations

import json
from typing import Any

from agentic.guardrails.base import Guardrail, GuardrailVerdict, guardrail_registry
from agentic.llm.base import Message

_JUDGE_PROMPT = """You are a groundedness auditor. Given source CONTEXT and an ANSWER,
decide whether every factual claim in the ANSWER is supported by the CONTEXT or is
general knowledge that needs no source. Respond with ONLY JSON:
{{"grounded": true|false, "unsupported_claims": ["..."], "confidence": 0.0-1.0}}

CONTEXT:
{context}

ANSWER:
{answer}"""


@guardrail_registry.register("hallucination")
class HallucinationGuardrail(Guardrail):
    name = "hallucination"

    def __init__(self, action: str = "flag", **_: Any) -> None:
        self.action = action

    async def check(self, text: str, context: dict[str, Any]) -> GuardrailVerdict:
        judge = context.get("judge")
        retrieved: str = context.get("retrieved_context", "")
        if judge is None or not retrieved.strip():
            return GuardrailVerdict(guardrail=self.name, reason="skipped (no judge or no retrieved context)")

        response = await judge.generate(
            [Message(role="user", content=_JUDGE_PROMPT.format(context=retrieved[:8000], answer=text[:4000]))]
        )
        try:
            data = json.loads(response.text.strip().strip("`").removeprefix("json"))
        except (json.JSONDecodeError, AttributeError):
            return GuardrailVerdict(guardrail=self.name, action="flag", reason="judge output unparsable")

        if data.get("grounded", True):
            return GuardrailVerdict(guardrail=self.name, details=data)
        return GuardrailVerdict(
            guardrail=self.name,
            action="block" if self.action == "block" else "flag",
            reason="Answer contains claims unsupported by retrieved context",
            details=data,
        )
