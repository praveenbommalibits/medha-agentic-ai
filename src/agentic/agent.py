"""Agent — the facade that assembles every layer from an AgentConfig.

    agent = Agent.from_yaml("configs/agent.example.yaml")
    result = await agent.run("What's our refund policy?")

All components are resolved through registries, so agent.yaml alone decides
which LLM provider, vector store, embedder, tools, and guardrails are wired in.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from agentic.config.loader import load_agent_config
from agentic.config.schema import AgentConfig
from agentic.config.settings import settings
from agentic.guardrails.base import Guardrail, guardrail_registry
from agentic.inputs.models import AgentInput
from agentic.llm.base import LLMProvider, llm_registry
from agentic.llmops.cost import CostTracker
from agentic.llmops.tracing import Tracer
from agentic.memory.episodic import EpisodicMemory
from agentic.memory.knowledge_graph import knowledge_graph_registry
from agentic.memory.vector.base import Document, embedder_registry, vector_store_registry
from agentic.orchestration.engine import AgentEngine
from agentic.orchestration.state import AgentResult
from agentic.platform.audit import AuditLogger
from agentic.tools.base import Tool, tool_registry


class Agent:
    def __init__(self, config: AgentConfig) -> None:
        self.config = config

        # LLM (primary + optional judge)
        model_config = config.model
        self.llm: LLMProvider = llm_registry.create(
            model_config.provider,
            model=model_config.model,
            max_tokens=model_config.max_tokens,
            **model_config.params,
        )
        self.judge: LLMProvider | None = None
        needs_judge = (
            config.llmops.evaluation.enabled
            or config.guardrails.hallucination.enabled
            or config.guardrails.confidence.use_llm
            or config.guardrails.moderation.use_llm
        )
        if needs_judge:
            self.judge = llm_registry.create(
                model_config.judge_provider or model_config.provider,
                model=model_config.judge_model or model_config.model,
                max_tokens=1024,
            )

        # Memory
        vs_config = config.memory.vector_store
        self.vector_store = None
        if vs_config.enabled:
            embedder = embedder_registry.create(vs_config.embedder, **vs_config.embedder_params)
            self.vector_store = vector_store_registry.create(
                vs_config.provider,
                collection=vs_config.collection,
                embedder=embedder,
                **vs_config.params,
            )
        self.episodic = (
            EpisodicMemory(settings.data_dir / f"{config.name}-episodic.db")
            if config.memory.episodic.enabled
            else None
        )
        kg_config = config.memory.knowledge_graph
        self.knowledge_graph = (
            knowledge_graph_registry.create(kg_config.provider, **kg_config.params)
            if kg_config.enabled
            else None
        )

        # Tools
        self.tools: dict[str, Tool] = {name: tool_registry.create(name) for name in config.tools}

        # Guardrails
        self.input_guardrails = self._build_guardrails(config.guardrails.input)
        self.output_guardrails = self._build_guardrails(config.guardrails.output)

        # LLMOps + platform
        exporter = config.llmops.tracing.exporter or settings.trace_exporter
        self.tracer = Tracer(exporter=exporter, data_dir=settings.data_dir)
        self.cost_tracker = CostTracker(config.llmops.pricing)
        self.audit = AuditLogger(settings.data_dir, enabled=config.platform.audit_log)

        self.engine = AgentEngine(
            config=config,
            llm=self.llm,
            tools=self.tools,
            input_guardrails=self.input_guardrails,
            output_guardrails=self.output_guardrails,
            tracer=self.tracer,
            cost_tracker=self.cost_tracker,
            audit=self.audit,
            vector_store=self.vector_store,
            episodic=self.episodic,
            knowledge_graph=self.knowledge_graph,
            judge=self.judge,
        )

    def _build_guardrails(self, names: list[str]) -> list[Guardrail]:
        g = self.config.guardrails
        kwargs_by_name: dict[str, dict[str, Any]] = {
            "pii": g.pii.model_dump(),
            "moderation": g.moderation.model_dump(),
            "hallucination": g.hallucination.model_dump(exclude={"enabled"}),
            "confidence": g.confidence.model_dump(),
        }
        return [guardrail_registry.create(name, **kwargs_by_name.get(name, {})) for name in names]

    # ── construction ─────────────────────────────────────────────────────────
    @classmethod
    def from_yaml(cls, path: str | Path) -> "Agent":
        return cls(load_agent_config(path))

    # ── knowledge ingestion (RAG) ────────────────────────────────────────────
    async def ingest(self, documents: list[dict[str, Any]] | list[Document]) -> int:
        """Load documents into the vector store. Accepts Document objects or
        dicts with {id, text, metadata?}."""
        if self.vector_store is None:
            raise RuntimeError("Vector store is disabled for this agent (memory.vector_store.enabled)")
        docs = [d if isinstance(d, Document) else Document.model_validate(d) for d in documents]
        await self.vector_store.add(docs)
        return len(docs)

    # ── run ──────────────────────────────────────────────────────────────────
    async def run(self, prompt_or_input: str | AgentInput, **kwargs: Any) -> AgentResult:
        agent_input = (
            prompt_or_input
            if isinstance(prompt_or_input, AgentInput)
            else AgentInput(prompt=prompt_or_input, **kwargs)
        )
        return await self.engine.run(agent_input)

    def run_sync(self, prompt_or_input: str | AgentInput, **kwargs: Any) -> AgentResult:
        return asyncio.run(self.run(prompt_or_input, **kwargs))
