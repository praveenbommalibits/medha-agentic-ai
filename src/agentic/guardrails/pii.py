"""PII / data-protection guardrail.

Regex-based detection with redaction, blocking, or flag-only modes. Patterns
cover the common entity set; extend `PATTERNS` or plug a dedicated engine
(e.g. Presidio) behind the same Guardrail interface for stricter regimes.
"""

from __future__ import annotations

import re
from typing import Any

from agentic.guardrails.base import Guardrail, GuardrailVerdict, guardrail_registry

PATTERNS: dict[str, re.Pattern] = {
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "phone": re.compile(r"(?<![\w.])\+?\d[\d\s().-]{7,}\d(?![\w.])"),
    "credit_card": re.compile(r"\b(?:\d[ -]?){13,19}\b"),
    "iban": re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "ip_address": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
}


@guardrail_registry.register("pii")
class PIIGuardrail(Guardrail):
    name = "pii"

    def __init__(self, action: str = "redact", entities: list[str] | None = None, **_: Any) -> None:
        self.action = action
        self.entities = entities or list(PATTERNS)

    async def check(self, text: str, context: dict[str, Any]) -> GuardrailVerdict:
        found: dict[str, int] = {}
        redacted = text
        for entity in self.entities:
            pattern = PATTERNS.get(entity)
            if pattern is None:
                continue
            matches = pattern.findall(redacted)
            if matches:
                found[entity] = len(matches)
                redacted = pattern.sub(f"[REDACTED_{entity.upper()}]", redacted)

        if not found:
            return GuardrailVerdict(guardrail=self.name)

        if self.action == "block":
            return GuardrailVerdict(
                guardrail=self.name, action="block",
                reason=f"PII detected: {', '.join(found)}", details={"entities": found},
            )
        if self.action == "flag":
            return GuardrailVerdict(
                guardrail=self.name, action="flag",
                reason=f"PII detected (flag only): {', '.join(found)}", details={"entities": found},
            )
        return GuardrailVerdict(
            guardrail=self.name, action="redact", modified_text=redacted,
            reason=f"PII redacted: {', '.join(found)}", details={"entities": found},
        )
