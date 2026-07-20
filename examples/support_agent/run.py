"""Run the sample support agent from the command line — with ANY model.

    # Anthropic (default; needs ANTHROPIC_API_KEY)
    python examples/support_agent/run.py "Where is my order ORD-1001?"

    # Fully local via Ollama — no API key at all
    python examples/support_agent/run.py --provider openai_compatible \
        --model llama3.2 --base-url http://localhost:11434/v1 "Where is my order ORD-1001?"

    # Any OpenAI-compatible endpoint (OpenAI, Azure, vLLM, TGI)
    python examples/support_agent/run.py --provider openai_compatible --model gpt-4o "..."

    # Offline mock — full pipeline, zero keys (CI/demo)
    python examples/support_agent/run.py --mock "What's the refund policy?"

Model selection precedence: CLI flags > AGENT_PROVIDER/AGENT_MODEL env vars >
the defaults in agent.yaml.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))  # make tools.py importable

import tools  # noqa: E402,F401 — registers lookup_order and exposes KNOWLEDGE_BASE

from agentic import Agent  # noqa: E402
from agentic.config.loader import load_agent_config  # noqa: E402


async def main() -> None:
    parser = argparse.ArgumentParser(description="Sample support agent")
    parser.add_argument("prompt", nargs="?", default="What is the refund policy?")
    parser.add_argument("--mock", action="store_true", help="use the offline mock LLM (no API key)")
    parser.add_argument("--provider", help="LLM provider: anthropic | openai_compatible | mock | <custom>")
    parser.add_argument("--model", help="model id, e.g. claude-opus-4-8, llama3.2, gpt-4o, qwen2.5")
    parser.add_argument("--base-url", help="endpoint for openai_compatible (Ollama: http://localhost:11434/v1)")
    parser.add_argument("--session", default="demo-session", help="session id (episodic memory key)")
    args = parser.parse_args()

    config = load_agent_config(HERE / "agent.yaml")
    if args.mock:
        config.model.provider, config.model.model = "mock", "mock-1"
    if args.provider:
        config.model.provider = args.provider
    if args.model:
        config.model.model = args.model
    if args.base_url:
        config.model.params["base_url"] = args.base_url

    agent = Agent(config)
    await agent.ingest(tools.KNOWLEDGE_BASE)

    result = await agent.run(args.prompt, session_id=args.session, user_id="demo-user")

    print("\n" + "═" * 72)
    print(f"AGENT     : {config.name} v{config.version}  (model: {config.model.provider}/{config.model.model})")
    print(f"OUTCOME   : {result.outcome}")
    if result.confidence is not None:
        print(f"CONFIDENCE: {result.confidence:.2f}")
    if result.tool_executions:
        print(f"TOOLS     : {', '.join(t.tool for t in result.tool_executions)}")
    flags = [
        f"{v.guardrail}:{v.action}"
        for report in (result.input_guardrails, result.output_guardrails)
        if report
        for v in report.verdicts
        if v.action != "allow"
    ]
    if flags:
        print(f"GUARDRAILS: {', '.join(flags)}")
    print(f"USAGE     : {result.usage.input_tokens} in / {result.usage.output_tokens} out "
          f"(${result.cost_usd:.6f})")
    print("═" * 72)
    print(result.text)


if __name__ == "__main__":
    asyncio.run(main())
