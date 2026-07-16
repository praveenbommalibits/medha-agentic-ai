"""agentic — production-grade enterprise AI agent framework.

Layers (mirroring the reference architecture):
  1. inputs         — normalized request envelope (prompt, history, files, context)
  2. orchestration  — the Plan → Reason → Act → Respond loop
  3. memory         — working / vector (RAG) / knowledge graph / episodic
  4. guardrails     — safety, moderation, PII, hallucination, confidence
  5. llmops         — tracing, cost, evaluation (LLM-as-judge), gating
  6. platform       — auth, audit, tenancy, versioning (foundation for all layers)
"""

from agentic.agent import Agent

__version__ = "0.1.0"
__all__ = ["Agent", "__version__"]
