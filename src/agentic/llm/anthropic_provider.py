"""Anthropic (Claude) provider — the default backend.

Uses the official `anthropic` SDK (async client). Credentials resolve from the
environment (ANTHROPIC_API_KEY / `ant auth login` profile).
"""

from __future__ import annotations

from typing import Any

from agentic.llm.base import LLMProvider, LLMResponse, Message, ToolCall, Usage, llm_registry


@llm_registry.register("anthropic")
class AnthropicProvider(LLMProvider):
    def __init__(self, model: str = "claude-opus-4-8", max_tokens: int = 4096, **params: Any) -> None:
        super().__init__(model, max_tokens, **params)
        try:
            import anthropic
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "The 'anthropic' package is required for the anthropic provider. "
                "Install with: pip install 'agentic-ai-prod[anthropic]'"
            ) from e
        self._client = anthropic.AsyncAnthropic()

    @staticmethod
    def _to_anthropic_messages(messages: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "assistant":
                blocks: list[dict[str, Any]] = []
                if m.content:
                    blocks.append({"type": "text", "text": m.content})
                for tc in m.tool_calls:
                    blocks.append(
                        {"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments}
                    )
                out.append({"role": "assistant", "content": blocks or m.content})
            elif m.role == "tool":
                out.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": m.tool_call_id,
                                "content": m.content,
                            }
                        ],
                    }
                )
            else:
                out.append({"role": "user", "content": m.content})
        return out

    async def generate(
        self,
        messages: list[Message],
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": self._to_anthropic_messages(messages),
            **self.params,
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = [
                {"name": t["name"], "description": t["description"], "input_schema": t["input_schema"]}
                for t in tools
            ]

        response = await self._client.messages.create(**kwargs)

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(id=block.id, name=block.name, arguments=dict(block.input)))

        return LLMResponse(
            text="".join(text_parts),
            tool_calls=tool_calls,
            stop_reason=response.stop_reason,
            usage=Usage(
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
            ),
            model=response.model,
        )
