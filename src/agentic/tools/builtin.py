"""Built-in tools — safe, dependency-free basics every agent can enable.

Real integrations (CRM, ERP, email, payments, internal APIs) belong in your
project: define them with @tool next to your agent and list them in agent.yaml.
See examples/support_agent/tools.py for the pattern.
"""

from __future__ import annotations

import ast
import operator
from datetime import datetime, timezone

import httpx

from agentic.tools.base import tool


@tool("current_time", "Get the current date and time in UTC (ISO 8601).")
async def current_time() -> str:
    return datetime.now(timezone.utc).isoformat()


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Only basic arithmetic is allowed")


@tool(
    "calculator",
    "Evaluate a basic arithmetic expression (+, -, *, /, **, %). Example: '2 * (3 + 4)'.",
    {
        "type": "object",
        "properties": {"expression": {"type": "string", "description": "Arithmetic expression"}},
        "required": ["expression"],
    },
)
async def calculator(expression: str) -> str:
    return str(_safe_eval(ast.parse(expression, mode="eval")))


@tool(
    "http_get",
    "Fetch a URL over HTTP GET and return the response body (truncated to 8000 chars). "
    "Use for public REST APIs and web pages.",
    {
        "type": "object",
        "properties": {"url": {"type": "string", "description": "Absolute http(s) URL"}},
        "required": ["url"],
    },
)
async def http_get(url: str) -> str:
    if not url.startswith(("http://", "https://")):
        raise ValueError("URL must start with http:// or https://")
    async with httpx.AsyncClient(timeout=20, follow_redirects=True) as client:
        response = await client.get(url)
        response.raise_for_status()
        return response.text[:8000]
