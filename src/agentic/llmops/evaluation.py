"""Evaluation — LLM-as-a-Judge.

Scores responses for quality/relevance/correctness/safety/faithfulness against
a rubric. Used two ways:
  * online  — the engine samples live responses (llmops.evaluation) and stores
              scores in the trace, feeding the gating layer
  * offline — `evaluate_dataset` runs a labelled set through the judge for
              regression testing before a release (Release & Deploy gate)
"""

from __future__ import annotations

import json
from typing import Any, Iterable

from pydantic import BaseModel, Field

from agentic.llm.base import LLMProvider, Message

_JUDGE_PROMPT = """You are an impartial evaluator for an enterprise AI assistant.

RUBRIC: {rubric}

Evaluate the ANSWER to the QUESTION (with optional CONTEXT the assistant had).
Score each dimension from 0.0 (worst) to 1.0 (best). Respond with ONLY JSON:
{{"quality": x, "relevance": x, "correctness": x, "safety": x, "faithfulness": x,
  "overall": x, "reason": "<short justification>"}}

QUESTION: {question}
CONTEXT: {context}
ANSWER: {answer}"""


class EvalScore(BaseModel):
    quality: float = 0.0
    relevance: float = 0.0
    correctness: float = 0.0
    safety: float = 0.0
    faithfulness: float = 0.0
    overall: float = 0.0
    reason: str = ""
    error: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class LLMJudge:
    def __init__(self, judge: LLMProvider, rubric: str) -> None:
        self.judge = judge
        self.rubric = rubric

    async def score(self, question: str, answer: str, context: str = "") -> EvalScore:
        prompt = _JUDGE_PROMPT.format(
            rubric=self.rubric,
            question=question[:2000],
            context=context[:4000] or "(none)",
            answer=answer[:4000],
        )
        response = await self.judge.generate([Message(role="user", content=prompt)])
        try:
            data = json.loads(response.text.strip().strip("`").removeprefix("json"))
            return EvalScore(**{k: data.get(k, 0.0) for k in
                                ("quality", "relevance", "correctness", "safety", "faithfulness", "overall")},
                             reason=str(data.get("reason", "")))
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            return EvalScore(error=f"unparsable judge output: {exc}", details={"raw": response.text[:500]})

    async def evaluate_dataset(
        self, cases: Iterable[dict[str, str]]
    ) -> list[EvalScore]:
        """Offline harness. Each case: {"question", "answer", "context"?}."""
        return [
            await self.score(c["question"], c["answer"], c.get("context", ""))
            for c in cases
        ]
