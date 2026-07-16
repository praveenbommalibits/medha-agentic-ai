"""Deterministic mock provider — offline tests, CI, and demos without API keys.

Behaviour: pass `script` (a list of LLMResponse-shaped dicts) to replay
responses in order, or leave it empty for a sensible default (echo; calls the
first available tool once when the prompt mentions a tool name).
"""

from __future__ import annotations

from typing import Any

from agentic.llm.base import LLMProvider, LLMResponse, Message, ToolCall, Usage, llm_registry


@llm_registry.register("mock")
class MockProvider(LLMProvider):
    def __init__(
        self,
        model: str = "mock-1",
        max_tokens: int = 4096,
        script: list[dict[str, Any]] | None = None,
        **params: Any,
    ) -> None:
        super().__init__(model, max_tokens, **params)
        self._script = [LLMResponse.model_validate(s) for s in (script or [])]
        self._cursor = 0
        self.calls: list[dict[str, Any]] = []  # inspection hook for tests

    async def generate(
        self,
        messages: list[Message],
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        self.calls.append({"messages": [m.model_dump() for m in messages], "system": system})

        if self._cursor < len(self._script):
            response = self._script[self._cursor]
            self._cursor += 1
            return response

        last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        already_called_tool = any(m.role == "tool" for m in messages)

        if tools and not already_called_tool:
            mentioned = next((t for t in tools if t["name"].lower() in last_user.lower()), None)
            if mentioned:
                return LLMResponse(
                    tool_calls=[ToolCall(id="mock-tc-1", name=mentioned["name"], arguments={})],
                    stop_reason="tool_use",
                    usage=Usage(input_tokens=25, output_tokens=10),
                    model=self.model,
                )

        return LLMResponse(
            text=f"[mock:{self.model}] response to: {last_user[:200]}",
            stop_reason="end_turn",
            usage=Usage(input_tokens=25, output_tokens=15),
            model=self.model,
        )
