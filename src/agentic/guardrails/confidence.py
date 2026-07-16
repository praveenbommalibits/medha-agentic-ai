"""Confidence scoring (output stage).

Attaches a 0..1 confidence score to every response; the gating layer can then
refuse to serve low-confidence answers (llmops.gating.min_confidence).

Heuristic mode (default, free): penalizes hedging language and empty answers.
LLM mode (use_llm: true): asks the judge model for a calibrated score.
"""

from __future__ import annotations

import json
import re
from typing import Any

from agentic.guardrails.base import Guardrail, GuardrailVerdict, guardrail_registry
from agentic.llm.base import Message

_HEDGES = re.compile(
    r"\b(i (don't|do not) know|i'?m not sure|cannot determine|no information|unclear|"
    r"i (can't|cannot) (find|answer|help)|might be|possibly|it seems|i guess)\b",
    re.IGNORECASE,
)

_JUDGE_PROMPT = """Rate how confident an expert reviewer should be that the ANSWER below
correctly and completely addresses the QUESTION, given the available CONTEXT.
Respond with ONLY JSON: {{"confidence": 0.0-1.0, "reason": "<short>"}}

QUESTION: {question}
CONTEXT: {context}
ANSWER: {answer}"""


@guardrail_registry.register("confidence")
class ConfidenceGuardrail(Guardrail):
    name = "confidence"

    def __init__(self, enabled: bool = True, use_llm: bool = False, **_: Any) -> None:
        self.enabled = enabled
        self.use_llm = use_llm

    async def check(self, text: str, context: dict[str, Any]) -> GuardrailVerdict:
        if not self.enabled:
            return GuardrailVerdict(guardrail=self.name, details={"confidence": 1.0})

        judge = context.get("judge")
        if self.use_llm and judge is not None:
            response = await judge.generate(
                [
                    Message(
                        role="user",
                        content=_JUDGE_PROMPT.format(
                            question=context.get("prompt", "")[:2000],
                            context=context.get("retrieved_context", "")[:4000],
                            answer=text[:4000],
                        ),
                    )
                ]
            )
            try:
                data = json.loads(response.text.strip().strip("`").removeprefix("json"))
                score = float(data.get("confidence", 0.5))
            except (json.JSONDecodeError, ValueError, AttributeError):
                score, data = 0.5, {"reason": "judge output unparsable"}
            return GuardrailVerdict(guardrail=self.name, details={"confidence": score, **data})

        # Heuristic scoring
        score = 0.9
        if not text.strip():
            score = 0.0
        elif _HEDGES.search(text):
            score = 0.4
        elif len(text.strip()) < 20:
            score = 0.6
        return GuardrailVerdict(guardrail=self.name, details={"confidence": score, "method": "heuristic"})
