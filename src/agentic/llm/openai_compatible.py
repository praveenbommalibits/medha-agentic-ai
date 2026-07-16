"""OpenAI-compatible provider.

One backend covers OpenAI itself and every server speaking its API:
vLLM (open-weight Qwen/Llama, on-prem/air-gapped), Ollama, Azure OpenAI, TGI.
Point `base_url` (or OPENAI_BASE_URL) at the endpoint and pick the model.
"""

from __future__ import annotations

import json
import os
from typing import Any

from agentic.llm.base import LLMProvider, LLMResponse, Message, ToolCall, Usage, llm_registry


@llm_registry.register("openai_compatible")
class OpenAICompatibleProvider(LLMProvider):
    def __init__(
        self,
        model: str = "gpt-4o",
        max_tokens: int = 4096,
        base_url: str | None = None,
        api_key: str | None = None,
        **params: Any,
    ) -> None:
        super().__init__(model, max_tokens, **params)
        try:
            import openai
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "The 'openai' package is required for the openai_compatible provider. "
                "Install with: pip install 'agentic-ai-prod[openai]'"
            ) from e
        self._client = openai.AsyncOpenAI(
            base_url=base_url or os.environ.get("OPENAI_BASE_URL") or None,
            # Local servers (vLLM/Ollama) accept any non-empty key
            api_key=api_key or os.environ.get("OPENAI_API_KEY") or "not-needed",
        )

    @staticmethod
    def _to_openai_messages(messages: list[Message], system: str | None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if system:
            out.append({"role": "system", "content": system})
        for m in messages:
            if m.role == "assistant":
                msg: dict[str, Any] = {"role": "assistant", "content": m.content or None}
                if m.tool_calls:
                    msg["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                        }
                        for tc in m.tool_calls
                    ]
                out.append(msg)
            elif m.role == "tool":
                out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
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
            "messages": self._to_openai_messages(messages, system),
            **self.params,
        }
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["input_schema"],
                    },
                }
                for t in tools
            ]

        response = await self._client.chat.completions.create(**kwargs)
        choice = response.choices[0]

        tool_calls: list[ToolCall] = []
        for tc in choice.message.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_raw": tc.function.arguments}
            tool_calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))

        usage = response.usage
        return LLMResponse(
            text=choice.message.content or "",
            tool_calls=tool_calls,
            stop_reason=choice.finish_reason,
            usage=Usage(
                input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            ),
            model=response.model,
        )
