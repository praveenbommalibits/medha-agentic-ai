"""Provider-agnostic LLM interface.

The engine speaks only these types; each provider translates them to its own
wire format. Adding a provider = subclass LLMProvider + @llm_registry.register.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field

from agentic.registry import Registry


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Message(BaseModel):
    role: Literal["user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)  # assistant only
    tool_call_id: str | None = None  # tool only
    name: str | None = None  # tool only


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


class LLMResponse(BaseModel):
    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    stop_reason: str | None = None
    usage: Usage = Usage()
    model: str = ""
    raw: dict[str, Any] | None = None


class LLMProvider(ABC):
    """A chat-completion backend with native tool calling."""

    def __init__(self, model: str, max_tokens: int = 4096, **params: Any) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.params = params

    @abstractmethod
    async def generate(
        self,
        messages: list[Message],
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,  # [{name, description, input_schema}]
    ) -> LLMResponse:
        ...


llm_registry: Registry[LLMProvider] = Registry("llm provider")
