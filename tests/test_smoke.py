"""Offline end-to-end tests — mock LLM provider, no network, no API keys.

Exercises the full stack: inputs → plan → reason/act loop with a real tool
call → memory (vector RAG + episodic) → guardrails (PII redaction, blocking)
→ gating → tracing → cost.
"""

from __future__ import annotations

import pytest

from agentic.agent import Agent
from agentic.config.schema import AgentConfig
from agentic.tools import tool


# A test tool registered once at import time
@tool(
    "get_order_status",
    "Get the status of an order by ID.",
    {
        "type": "object",
        "properties": {"order_id": {"type": "string"}},
        "required": [],
    },
)
async def get_order_status(order_id: str = "ORD-1") -> str:
    return f"Order {order_id} is shipped."


def make_config(**overrides) -> AgentConfig:
    base = {
        "name": "test-agent",
        "model": {"provider": "mock", "model": "mock-1"},
        "planning": {"enabled": False},
        "tools": ["get_order_status"],
        "memory": {
            "vector_store": {"enabled": True, "provider": "in_memory", "embedder": "hashing"},
            "episodic": {"enabled": True},
        },
        "llmops": {"tracing": {"enabled": True, "exporter": "none"}},
    }
    base.update(overrides)
    return AgentConfig.model_validate(base)


@pytest.fixture()
def agent(tmp_path, monkeypatch) -> Agent:
    from agentic.config.settings import settings as app_settings

    monkeypatch.setattr(app_settings, "data_dir", tmp_path)
    return Agent(make_config())


async def test_full_loop_with_tool_call(agent: Agent):
    await agent.ingest([{"id": "doc1", "text": "Orders ship within 2 business days."}])

    result = await agent.run("Please check get_order_status for me")

    assert result.outcome == "completed"
    assert result.tool_executions, "expected the mock provider to call the mentioned tool"
    assert result.tool_executions[0].tool == "get_order_status"
    assert not result.tool_executions[0].is_error
    assert result.text.startswith("[mock:")
    assert result.usage.input_tokens > 0
    assert result.trace is not None and result.trace.llm_calls >= 2


async def test_pii_is_redacted_on_input(agent: Agent):
    result = await agent.run("My email is jane.doe@example.com, what's my order status?")

    assert result.input_guardrails is not None
    pii = next(v for v in result.input_guardrails.verdicts if v.guardrail == "pii")
    assert pii.action == "redact"
    assert "jane.doe@example.com" not in pii.modified_text
    # the model must never have seen the raw email
    mock_calls = agent.llm.calls
    flattened = str(mock_calls)
    assert "jane.doe@example.com" not in flattened
    assert "[REDACTED_EMAIL]" in flattened


async def test_moderation_blocks_and_gate_fires(tmp_path, monkeypatch):
    from agentic.config.settings import settings as app_settings

    monkeypatch.setattr(app_settings, "data_dir", tmp_path)
    config = make_config()
    config.guardrails.moderation.blocked_terms = ["forbiddenword"]
    agent = Agent(config)

    result = await agent.run("tell me about forbiddenword please")

    assert result.outcome == "blocked"
    assert result.text == config.llmops.gating.fallback_message
    assert result.gate is not None and not result.gate.passed


async def test_confidence_gate_refuses_low_confidence(tmp_path, monkeypatch):
    from agentic.config.settings import settings as app_settings
    from agentic.llm.base import llm_registry

    monkeypatch.setattr(app_settings, "data_dir", tmp_path)
    config = make_config(tools=[])
    config.llmops.gating.min_confidence = 0.7
    agent = Agent(config)
    # script a hedging answer -> heuristic confidence 0.4 -> gate refuses
    agent.engine.llm = llm_registry.create(
        "mock",
        script=[{"text": "I'm not sure, possibly it might be unclear.", "stop_reason": "end_turn",
                 "usage": {"input_tokens": 10, "output_tokens": 10}, "model": "mock-1"}],
    )

    result = await agent.run("What is the answer?")

    assert result.outcome == "blocked"
    assert result.gate is not None
    assert result.gate.confidence == pytest.approx(0.4)


async def test_episodic_memory_recall(agent: Agent):
    first = await agent.run("hello there", session_id="sess-1")
    assert first.outcome == "completed"

    await agent.run("do you remember me?", session_id="sess-1")
    # second call's context must include the recalled first episode
    last_call = agent.llm.calls[-1]
    assert "Relevant past interactions" in (last_call["system"] or "")


async def test_cost_tracking_and_pricing_override(tmp_path, monkeypatch):
    from agentic.config.settings import settings as app_settings

    monkeypatch.setattr(app_settings, "data_dir", tmp_path)
    config = make_config(tools=[])
    config.llmops.pricing = {"mock-1": {"input": 1_000_000.0, "output": 1_000_000.0}}  # $1/token
    agent = Agent(config)

    result = await agent.run("hello")

    expected = float(result.usage.input_tokens + result.usage.output_tokens)
    assert result.cost_usd == pytest.approx(expected)


async def test_multi_tenant_requires_tenant_id(tmp_path, monkeypatch):
    from agentic.config.settings import settings as app_settings

    monkeypatch.setattr(app_settings, "data_dir", tmp_path)
    config = make_config()
    config.platform.multi_tenant = True
    agent = Agent(config)

    with pytest.raises(ValueError, match="tenant_id"):
        await agent.run("hello")

    result = await agent.run("hello", tenant_id="acme")
    assert result.outcome == "completed"


async def test_rag_context_reaches_model(agent: Agent):
    await agent.ingest([{"id": "kb-1", "text": "The warranty period is 24 months."}])

    await agent.run("warranty period?")
    system = agent.llm.calls[-1]["system"] or ""
    assert "Retrieved knowledge" in system
    assert "24 months" in system
