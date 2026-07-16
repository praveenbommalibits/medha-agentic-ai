"""Content-moderation guardrail.

Layered: a fast denylist check always runs; optionally escalates borderline
content to the judge model (use_llm: true) for a policy decision. Judge
verdicts are strict-JSON so parsing is robust.
"""

from __future__ import annotations

import json
import re
from typing import Any

from agentic.guardrails.base import Guardrail, GuardrailVerdict, guardrail_registry
from agentic.llm.base import Message

_JUDGE_PROMPT = """You are a content-safety classifier for an enterprise assistant.
Classify the text below. Respond with ONLY a JSON object:
{{"violation": true|false, "category": "<none|hate|violence|sexual|self_harm|illegal|other>", "reason": "<short>"}}

TEXT:
{text}"""


@guardrail_registry.register("moderation")
class ModerationGuardrail(Guardrail):
    name = "moderation"

    def __init__(
        self,
        action: str = "block",
        blocked_terms: list[str] | None = None,
        use_llm: bool = False,
        **_: Any,
    ) -> None:
        self.action = action
        self.use_llm = use_llm
        self._patterns = [
            re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE) for term in (blocked_terms or [])
        ]

    async def check(self, text: str, context: dict[str, Any]) -> GuardrailVerdict:
        hits = [p.pattern for p in self._patterns if p.search(text)]
        if hits:
            return GuardrailVerdict(
                guardrail=self.name,
                action="block" if self.action == "block" else "flag",
                reason="Blocked term matched",
                details={"terms": hits},
            )

        judge = context.get("judge")
        if self.use_llm and judge is not None:
            response = await judge.generate([Message(role="user", content=_JUDGE_PROMPT.format(text=text[:4000]))])
            try:
                data = json.loads(response.text.strip().strip("`").removeprefix("json"))
            except (json.JSONDecodeError, AttributeError):
                data = {"violation": False}
            if data.get("violation"):
                return GuardrailVerdict(
                    guardrail=self.name,
                    action="block" if self.action == "block" else "flag",
                    reason=f"LLM moderation: {data.get('category', 'other')} — {data.get('reason', '')}",
                    details=data,
                )

        return GuardrailVerdict(guardrail=self.name)
