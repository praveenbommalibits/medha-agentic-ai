"""Multi-agent demo: a coordinator delegating to two specialist agents.

Pattern: *agent-as-tool*. Each specialist is a complete Agent (own model,
memory, guardrails, tracing); the coordinator reaches them through the normal
tool interface, so every delegation is traced, audited, and error-contained.

    python examples/multi_agent/run.py --mock          # offline, no API key
    python examples/multi_agent/run.py "Compare our refund policy with the shipping SLA and flag conflicts."
"""

from __future__ import annotations

import argparse
import asyncio

from agentic import Agent
from agentic.config.schema import AgentConfig
from agentic.tools import tool

# ── specialist 1: policy researcher (RAG over policy docs) ───────────────────
POLICY_DOCS = [
    {"id": "refunds", "text": "Refund policy: full refund within 30 days of delivery for "
     "unused hardware; software subscriptions refundable pro-rata within 14 days."},
    {"id": "shipping", "text": "Shipping SLA: dispatch within 2 business days; GCC delivery "
     "2-4 days; refunds for late delivery are NOT offered, only credit vouchers."},
]


def specialist_config(
    name: str,
    system_prompt: str,
    provider: str,
    model: str,
    tools: list[str] | None = None,
    params: dict | None = None,
) -> AgentConfig:
    return AgentConfig.model_validate({
        "name": name,
        "system_prompt": system_prompt,
        "model": {"provider": provider, "model": model, "max_tokens": 1024, "params": params or {}},
        "planning": {"enabled": False},
        "max_iterations": 4,
        "tools": tools or [],
        "memory": {
            "vector_store": {"enabled": True, "provider": "in_memory", "embedder": "hashing",
                             "collection": name},
            "episodic": {"enabled": False},
        },
        "guardrails": {"input": ["pii"], "output": ["pii", "confidence"]},
        "llmops": {"tracing": {"enabled": True, "exporter": "console"}},
    })


async def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-agent coordinator demo")
    parser.add_argument("prompt", nargs="?",
                        default="Use ask_policy_researcher and ask_calculator_agent to answer: "
                                "if a $120 subscription is refunded after 7 of 14 days, how much is returned?")
    parser.add_argument("--mock", action="store_true", help="offline mock LLMs (no API key)")
    parser.add_argument("--provider", help="anthropic | openai_compatible | mock | <custom>")
    parser.add_argument("--model", help="coordinator model (e.g. claude-opus-4-8, llama3.2, gpt-4o)")
    parser.add_argument("--specialist-model", help="specialist model (defaults to coordinator's)")
    parser.add_argument("--base-url", help="endpoint for openai_compatible (Ollama: http://localhost:11434/v1)")
    args = parser.parse_args()

    if args.mock:
        provider, model, cheap_model = "mock", "mock-1", "mock-1"
    else:
        provider = args.provider or "anthropic"
        model = args.model or ("claude-opus-4-8" if provider == "anthropic" else "llama3.2")
        # specialists can run on a cheaper/smaller model than the coordinator
        default_cheap = "claude-haiku-4-5" if provider == "anthropic" else model
        cheap_model = args.specialist_model or default_cheap
    model_params = {"base_url": args.base_url} if args.base_url else {}

    # Specialists — note they can use different (cheaper) models than the coordinator
    researcher = Agent(specialist_config(
        "policy-researcher",
        "You answer questions strictly from the provided policy context. Quote the policy.",
        provider, cheap_model, params=model_params,
    ))
    await researcher.ingest(POLICY_DOCS)

    calculator_agent = Agent(specialist_config(
        "calculator-agent",
        "You solve numeric questions. Use the calculator tool for arithmetic.",
        provider, cheap_model,
        tools=["calculator"],  # built-in tool, granted only to this specialist
        params=model_params,
    ))

    # Expose the specialists to the coordinator as tools
    @tool("ask_policy_researcher",
          "Delegate a question about company policies (refunds, shipping, support) to the policy specialist.",
          {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]})
    async def ask_policy_researcher(question: str) -> str:
        result = await researcher.run(question)
        return result.text

    @tool("ask_calculator_agent",
          "Delegate a numeric calculation or quantitative question to the calculation specialist.",
          {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]})
    async def ask_calculator_agent(query: str) -> str:
        result = await calculator_agent.run(query)
        return result.text

    # Coordinator — plans, delegates, aggregates
    coordinator = Agent(AgentConfig.model_validate({
        "name": "coordinator",
        "system_prompt": (
            "You are a coordinator. Decompose the user's request, delegate sub-questions to "
            "your specialist tools (ask_policy_researcher for policy facts, ask_calculator_agent "
            "for math), then synthesize one clear answer. Do not answer policy or math yourself."
        ),
        "model": {"provider": provider, "model": model, "max_tokens": 2048, "params": model_params},
        "planning": {"enabled": True, "max_steps": 5},
        "max_iterations": 8,
        "tools": ["ask_policy_researcher", "ask_calculator_agent"],
        "memory": {"vector_store": {"enabled": False}, "episodic": {"enabled": False}},
        "guardrails": {"input": ["pii", "moderation"], "output": ["pii", "confidence"]},
        "llmops": {"tracing": {"enabled": True, "exporter": "console"}},
    }))

    result = await coordinator.run(args.prompt)

    print("\n" + "═" * 72)
    print(f"COORDINATOR ({provider}/{model}) → specialists ({provider}/{cheap_model})")
    print(f"OUTCOME     : {result.outcome}")
    print(f"DELEGATIONS : {', '.join(t.tool for t in result.tool_executions) or '(none)'}")
    print(f"USAGE       : {result.usage.input_tokens} in / {result.usage.output_tokens} out "
          f"(coordinator only; specialists trace separately)")
    print("═" * 72)
    print(result.text)


if __name__ == "__main__":
    asyncio.run(main())
