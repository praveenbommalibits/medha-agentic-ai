"""Layer 2 — Agent Orchestration Engine.

The iterative loop most agent implementations skip building properly:

    PLAN     understand the goal, decompose into steps (optional LLM call)
    REASON   model call with system prompt + memory context + tool specs
    ACT      execute requested tools, feed results back
    RESPOND  guardrail the answer, gate it, persist memory, return

Wrapped on both sides by the memory layer (retrieve before, persist after),
the guardrails layer (input & output pipelines), and LLMOps (every phase is a
traced span; usage and cost accumulate on the trace).
"""

from __future__ import annotations

import random
import time

from agentic.config.schema import AgentConfig
from agentic.guardrails.base import Guardrail, run_pipeline
from agentic.inputs.models import AgentInput
from agentic.llm.base import LLMProvider, Message, Usage
from agentic.llmops.cost import CostTracker
from agentic.llmops.evaluation import LLMJudge
from agentic.llmops.gating import evaluate_gate
from agentic.llmops.tracing import Tracer
from agentic.memory.episodic import Episode, EpisodicMemory
from agentic.memory.knowledge_graph import KnowledgeGraph
from agentic.memory.vector.base import VectorStore
from agentic.memory.working import WorkingMemory
from agentic.orchestration.state import AgentResult, ToolExecution
from agentic.platform.audit import AuditLogger
from agentic.platform.tenancy import tenant_scope
from agentic.tools.base import Tool

_PLAN_PROMPT = (
    "You are the planning module of an AI agent. Read the user's request and the "
    "available tools, then produce a short numbered plan (max {max_steps} steps) for "
    "how to fulfil it. Only plan; do not answer the request itself.\n\n"
    "Available tools: {tools}\n\nRequest: {prompt}"
)


class AgentEngine:
    def __init__(
        self,
        config: AgentConfig,
        llm: LLMProvider,
        tools: dict[str, Tool],
        input_guardrails: list[Guardrail],
        output_guardrails: list[Guardrail],
        tracer: Tracer,
        cost_tracker: CostTracker,
        audit: AuditLogger,
        vector_store: VectorStore | None = None,
        episodic: EpisodicMemory | None = None,
        knowledge_graph: KnowledgeGraph | None = None,
        judge: LLMProvider | None = None,
    ) -> None:
        self.config = config
        self.llm = llm
        self.tools = tools
        self.input_guardrails = input_guardrails
        self.output_guardrails = output_guardrails
        self.tracer = tracer
        self.cost_tracker = cost_tracker
        self.audit = audit
        self.vector_store = vector_store
        self.episodic = episodic
        self.knowledge_graph = knowledge_graph
        self.judge = judge

    # ── public entrypoint ────────────────────────────────────────────────────
    async def run(self, agent_input: AgentInput) -> AgentResult:
        if self.config.platform.multi_tenant and not agent_input.tenant_id:
            raise ValueError("multi_tenant is enabled: every request must carry tenant_id")

        with tenant_scope(agent_input.tenant_id):
            return await self._run(agent_input)

    # ── the loop ─────────────────────────────────────────────────────────────
    async def _run(self, agent_input: AgentInput) -> AgentResult:
        trace = self.tracer.start_trace(
            agent=self.config.name,
            agent_version=self.config.version,
            request_id=agent_input.request_id,
            session_id=agent_input.session_id,
            tenant_id=agent_input.tenant_id,
        )
        total_usage = Usage()
        result = AgentResult(text="")
        self.audit.log(
            "request.received",
            agent=self.config.name,
            request_id=agent_input.request_id,
            session_id=agent_input.session_id,
            tenant_id=agent_input.tenant_id,
            user_id=agent_input.user_id,
        )

        try:
            # 1 ─ INPUT GUARDRAILS ------------------------------------------------
            with self.tracer.span(trace, "guardrails.input"):
                prompt, input_report = await run_pipeline(
                    self.input_guardrails, agent_input.prompt, "input", {"judge": self.judge}
                )
            result.input_guardrails = input_report
            if input_report.blocked:
                return self._finish_blocked(result, trace, agent_input, total_usage, input_report=True)

            # 2 ─ CONTEXT & MEMORY RETRIEVAL --------------------------------------
            retrieved_context = ""
            with self.tracer.span(trace, "memory.retrieve") as span:
                retrieved_context = await self._retrieve_context(prompt, agent_input)
                span.attributes["context_chars"] = len(retrieved_context)

            system = self._build_system_prompt(retrieved_context, agent_input)
            working = WorkingMemory(self.config.memory.working.max_messages)
            for turn in agent_input.history:
                working.add(Message(role=turn.role, content=turn.content))
            working.add(Message(role="user", content=prompt))

            tool_specs = [t.spec() for t in self.tools.values()] or None

            # 3 ─ PLAN -------------------------------------------------------------
            if self.config.planning.enabled:
                with self.tracer.span(trace, "plan") as span:
                    plan_response = await self.llm.generate(
                        [
                            Message(
                                role="user",
                                content=_PLAN_PROMPT.format(
                                    max_steps=self.config.planning.max_steps,
                                    tools=", ".join(self.tools) or "(none)",
                                    prompt=prompt,
                                ),
                            )
                        ],
                        system=self.config.system_prompt,
                    )
                    total_usage += plan_response.usage
                    trace.llm_calls += 1
                    result.plan = plan_response.text.strip()
                    span.attributes["plan"] = result.plan[:1000]
                if result.plan:
                    working.add(Message(role="assistant", content=f"My plan:\n{result.plan}"))

            # 4 ─ REASON ↔ ACT loop --------------------------------------------------
            final_text = ""
            outcome = "completed"
            for iteration in range(self.config.max_iterations):
                with self.tracer.span(trace, f"reason.{iteration}") as span:
                    response = await self.llm.generate(working.messages, system=system, tools=tool_specs)
                    total_usage += response.usage
                    trace.llm_calls += 1
                    span.attributes.update(
                        stop_reason=response.stop_reason,
                        tool_calls=[tc.name for tc in response.tool_calls],
                    )

                working.add(
                    Message(role="assistant", content=response.text, tool_calls=response.tool_calls)
                )

                if not response.tool_calls:
                    final_text = response.text
                    break

                for tool_call in response.tool_calls:  # ACT
                    with self.tracer.span(trace, f"act.{tool_call.name}") as span:
                        started = time.time()
                        tool = self.tools.get(tool_call.name)
                        if tool is None:
                            content, is_error = f"Unknown tool: {tool_call.name}", True
                        else:
                            tool_result = await tool.safe_run(**tool_call.arguments)
                            content, is_error = tool_result.content, tool_result.is_error
                        duration_ms = (time.time() - started) * 1000
                        span.attributes.update(is_error=is_error, duration_ms=duration_ms)
                        result.tool_executions.append(
                            ToolExecution(
                                tool=tool_call.name,
                                arguments=tool_call.arguments,
                                result=content[:2000],
                                is_error=is_error,
                                duration_ms=duration_ms,
                            )
                        )
                        self.audit.log(
                            "tool.executed",
                            request_id=agent_input.request_id,
                            tool=tool_call.name,
                            is_error=is_error,
                        )
                        working.add(
                            Message(
                                role="tool",
                                content=content,
                                tool_call_id=tool_call.id,
                                name=tool_call.name,
                            )
                        )
            else:
                final_text = final_text or "I reached my step limit before completing this task."
                outcome = "max_iterations"

            # 5 ─ OUTPUT GUARDRAILS --------------------------------------------------
            with self.tracer.span(trace, "guardrails.output"):
                guarded_text, output_report = await run_pipeline(
                    self.output_guardrails,
                    final_text,
                    "output",
                    {"judge": self.judge, "prompt": prompt, "retrieved_context": retrieved_context},
                )
            result.output_guardrails = output_report

            # 6 ─ GATE ----------------------------------------------------------------
            gate = evaluate_gate(self.config.llmops.gating, input_report, output_report)
            result.gate = gate
            if not gate.passed:
                result.text = self.config.llmops.gating.fallback_message
                outcome = "blocked"
            else:
                result.text = guarded_text

            # 7 ─ ONLINE EVALUATION (sampled) ------------------------------------------
            eval_config = self.config.llmops.evaluation
            if eval_config.enabled and self.judge is not None and random.random() < eval_config.sample_rate:
                with self.tracer.span(trace, "evaluate"):
                    judge = LLMJudge(self.judge, eval_config.rubric)
                    result.evaluation = await judge.score(prompt, result.text, retrieved_context)

            # 8 ─ PERSIST EPISODIC MEMORY ----------------------------------------------
            if self.episodic is not None and self.config.memory.episodic.enabled:
                with self.tracer.span(trace, "memory.persist"):
                    self.episodic.store(
                        Episode(
                            session_id=agent_input.session_id,
                            user_id=agent_input.user_id,
                            tenant_id=agent_input.tenant_id,
                            prompt=agent_input.prompt,
                            response=result.text,
                            outcome=outcome,
                            metadata={"tools": [t.tool for t in result.tool_executions]},
                        )
                    )

            result.outcome = outcome
            return result

        except Exception as exc:
            result.outcome = "error"
            result.text = result.text or "An internal error occurred while handling this request."
            trace.outcome = "error"
            self.audit.log("request.error", request_id=agent_input.request_id, error=str(exc))
            raise
        finally:
            result.usage = total_usage
            if self.config.llmops.cost_tracking:
                result.cost_usd = self.cost_tracker.cost(self.llm.model, total_usage)
            trace.input_tokens = total_usage.input_tokens
            trace.output_tokens = total_usage.output_tokens
            trace.cost_usd = result.cost_usd
            trace.outcome = result.outcome
            if self.config.llmops.tracing.enabled:
                self.tracer.finish(trace)
            result.trace = trace
            self.audit.log(
                "request.completed",
                request_id=agent_input.request_id,
                outcome=result.outcome,
                input_tokens=total_usage.input_tokens,
                output_tokens=total_usage.output_tokens,
                cost_usd=result.cost_usd,
                guardrail_flags=[
                    v.guardrail
                    for report in (result.input_guardrails, result.output_guardrails)
                    if report
                    for v in report.verdicts
                    if v.action != "allow"
                ],
            )

    # ── helpers ──────────────────────────────────────────────────────────────
    def _finish_blocked(self, result, trace, agent_input, usage, input_report: bool) -> AgentResult:
        result.text = self.config.llmops.gating.fallback_message
        result.outcome = "blocked"
        result.gate = evaluate_gate(self.config.llmops.gating, result.input_guardrails, None)
        return result

    async def _retrieve_context(self, prompt: str, agent_input: AgentInput) -> str:
        sections: list[str] = []

        vs_config = self.config.memory.vector_store
        if self.vector_store is not None and vs_config.enabled:
            hits = await self.vector_store.search(prompt, top_k=vs_config.top_k, min_score=vs_config.min_score)
            if hits:
                docs = "\n---\n".join(f"[{h.document.id}] {h.document.text}" for h in hits)
                sections.append(f"## Retrieved knowledge\n{docs}")

        ep_config = self.config.memory.episodic
        if self.episodic is not None and ep_config.enabled:
            episodes = self.episodic.recall(
                agent_input.session_id, agent_input.user_id, limit=ep_config.recall_last
            )
            if episodes:
                lines = "\n".join(f"- Q: {e.prompt[:200]}\n  A: {e.response[:200]}" for e in episodes)
                sections.append(f"## Relevant past interactions\n{lines}")

        if agent_input.attachments:
            docs = "\n---\n".join(
                f"[{a.name}] {a.content[:4000]}" for a in agent_input.attachments if a.content
            )
            if docs:
                sections.append(f"## Attached documents\n{docs}")

        if agent_input.user_context:
            pairs = "\n".join(f"- {k}: {v}" for k, v in agent_input.user_context.items())
            sections.append(f"## Caller context\n{pairs}")

        return "\n\n".join(sections)

    def _build_system_prompt(self, retrieved_context: str, agent_input: AgentInput) -> str:
        parts = [self.config.system_prompt]
        if retrieved_context:
            parts.append(
                "Use the following context when relevant. If it does not contain the answer, "
                "say so rather than inventing one.\n\n" + retrieved_context
            )
        return "\n\n".join(parts)
