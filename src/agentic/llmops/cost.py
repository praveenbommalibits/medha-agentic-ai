"""Cost management & FinOps — per-request cost from token usage.

Built-in price table (USD per 1M tokens) covers common models; anything you
serve (fine-tuned, self-hosted, new releases) is added or overridden via
llmops.pricing in agent.yaml. Self-hosted models typically map to an
amortized infra rate rather than 0.
"""

from __future__ import annotations

from agentic.llm.base import Usage

# USD per 1M tokens: {model: {"input": x, "output": y}}
DEFAULT_PRICING: dict[str, dict[str, float]] = {
    "claude-fable-5": {"input": 10.00, "output": 50.00},
    "claude-opus-4-8": {"input": 5.00, "output": 25.00},
    "claude-opus-4-7": {"input": 5.00, "output": 25.00},
    "claude-opus-4-6": {"input": 5.00, "output": 25.00},
    "claude-sonnet-5": {"input": 3.00, "output": 15.00},
    "claude-sonnet-4-6": {"input": 3.00, "output": 15.00},
    "claude-haiku-4-5": {"input": 1.00, "output": 5.00},
    "mock-1": {"input": 0.0, "output": 0.0},
}


class CostTracker:
    def __init__(self, overrides: dict[str, dict[str, float]] | None = None) -> None:
        self.pricing = {**DEFAULT_PRICING, **(overrides or {})}

    def _rates(self, model: str) -> dict[str, float]:
        if model in self.pricing:
            return self.pricing[model]
        # tolerate dated/prefixed variants ("anthropic.claude-opus-4-8", "...-20260101")
        for known, rates in self.pricing.items():
            if known in model:
                return rates
        return {"input": 0.0, "output": 0.0}

    def cost(self, model: str, usage: Usage) -> float:
        rates = self._rates(model)
        return (usage.input_tokens * rates["input"] + usage.output_tokens * rates["output"]) / 1_000_000
