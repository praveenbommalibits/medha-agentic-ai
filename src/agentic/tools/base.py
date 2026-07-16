"""Tools & integrations layer.

A Tool is a named, JSON-schema-typed capability the agent can invoke during
the Act phase — calendar, CRM, knowledge base, email, payment gateway, or any
custom API. Register with @tool_registry.register or the @tool decorator.

Failures are returned to the model as error results (is_error=True) rather
than raised, so the agent can recover or explain — matching tool-use best
practice.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from abc import ABC, abstractmethod
from typing import Any, Awaitable, Callable

from pydantic import BaseModel

from agentic.registry import Registry


class ToolResult(BaseModel):
    content: str
    is_error: bool = False


class Tool(ABC):
    name: str
    description: str
    input_schema: dict[str, Any] = {"type": "object", "properties": {}, "required": []}

    @abstractmethod
    async def run(self, **kwargs: Any) -> str:
        ...

    async def safe_run(self, **kwargs: Any) -> ToolResult:
        try:
            return ToolResult(content=await self.run(**kwargs))
        except Exception as exc:  # noqa: BLE001 — model must see tool failures
            return ToolResult(content=f"Tool '{self.name}' failed: {exc}", is_error=True)

    def spec(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


tool_registry: Registry[Tool] = Registry("tool")


def tool(
    name: str,
    description: str,
    input_schema: dict[str, Any] | None = None,
) -> Callable[[Callable[..., Awaitable[str] | str]], type[Tool]]:
    """Turn a plain (sync or async) function into a registered Tool.

    @tool("get_time", "Current UTC time.")
    async def get_time() -> str: ...
    """

    def decorator(fn: Callable[..., Awaitable[str] | str]) -> type[Tool]:
        schema = input_schema or _schema_from_signature(fn)
        tool_name, tool_description = name, description

        class FunctionTool(Tool):
            name = tool_name
            description = tool_description
            input_schema = schema

            async def run(self, **kwargs: Any) -> str:
                result = fn(**kwargs)
                if asyncio.iscoroutine(result):
                    result = await result
                return result if isinstance(result, str) else json.dumps(result, default=str)

        FunctionTool.__name__ = f"{name}_tool"
        tool_registry.register(name)(FunctionTool)
        return FunctionTool

    return decorator


_PY_TO_JSON = {str: "string", int: "integer", float: "number", bool: "boolean", dict: "object", list: "array"}


def _schema_from_signature(fn: Callable) -> dict[str, Any]:
    properties: dict[str, Any] = {}
    required: list[str] = []
    for pname, param in inspect.signature(fn).parameters.items():
        json_type = _PY_TO_JSON.get(param.annotation, "string")
        properties[pname] = {"type": json_type}
        if param.default is inspect.Parameter.empty:
            required.append(pname)
    return {"type": "object", "properties": properties, "required": required}
