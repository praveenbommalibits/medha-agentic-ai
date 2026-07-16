"""Declarative agent definition — the schema behind agent.yaml.

Every component of the architecture is selected and tuned here:
model/provider, planning, memory backends, tools, guardrails, LLMOps and
platform behaviour. Building a new agent = writing a new YAML file.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    """Which LLM serves the agent. `provider` selects a registered backend;
    `params` is passed through untouched so provider-specific knobs work."""

    provider: str = "anthropic"  # anthropic | openai_compatible | mock | <your own>
    model: str = "claude-opus-4-8"
    max_tokens: int = 4096
    params: dict[str, Any] = Field(default_factory=dict)
    # Optional distinct model for judge duties (evaluation, hallucination check,
    # confidence). Falls back to the primary model when omitted.
    judge_provider: str | None = None
    judge_model: str | None = None


class PlanningConfig(BaseModel):
    enabled: bool = True
    # When enabled, a dedicated planning call decomposes the goal before the
    # reason/act loop starts. Disable for latency-sensitive single-shot agents.
    max_steps: int = 8


class WorkingMemoryConfig(BaseModel):
    max_messages: int = 40  # sliding window kept in the loop context


class VectorStoreConfig(BaseModel):
    enabled: bool = True
    provider: str = "in_memory"  # in_memory | chroma | qdrant | <your own>
    collection: str = "knowledge"
    top_k: int = 4
    min_score: float = 0.0
    embedder: str = "hashing"  # hashing (offline) | openai_compatible
    embedder_params: dict[str, Any] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)


class EpisodicMemoryConfig(BaseModel):
    enabled: bool = True
    recall_last: int = 3  # prior episodes surfaced into new runs


class KnowledgeGraphConfig(BaseModel):
    enabled: bool = False
    provider: str = "in_memory"
    params: dict[str, Any] = Field(default_factory=dict)


class MemoryConfig(BaseModel):
    working: WorkingMemoryConfig = WorkingMemoryConfig()
    vector_store: VectorStoreConfig = VectorStoreConfig()
    episodic: EpisodicMemoryConfig = EpisodicMemoryConfig()
    knowledge_graph: KnowledgeGraphConfig = KnowledgeGraphConfig()


class PIIConfig(BaseModel):
    action: Literal["redact", "block", "flag"] = "redact"
    entities: list[str] = Field(
        default_factory=lambda: ["email", "phone", "credit_card", "iban", "ssn", "ip_address"]
    )


class ModerationConfig(BaseModel):
    action: Literal["block", "flag"] = "block"
    blocked_terms: list[str] = Field(default_factory=list)
    use_llm: bool = False  # escalate to the judge model for nuanced cases


class HallucinationConfig(BaseModel):
    enabled: bool = False  # needs a judge model; grounds the answer against retrieved context
    action: Literal["block", "flag"] = "flag"


class ConfidenceConfig(BaseModel):
    enabled: bool = True
    use_llm: bool = False  # heuristic by default; judge model when true


class GuardrailsConfig(BaseModel):
    input: list[str] = Field(default_factory=lambda: ["pii", "moderation"])
    output: list[str] = Field(default_factory=lambda: ["pii", "moderation", "confidence"])
    pii: PIIConfig = PIIConfig()
    moderation: ModerationConfig = ModerationConfig()
    hallucination: HallucinationConfig = HallucinationConfig()
    confidence: ConfidenceConfig = ConfidenceConfig()


class TracingConfig(BaseModel):
    enabled: bool = True
    exporter: str | None = None  # overrides AGENTIC_TRACE_EXPORTER when set


class GatingConfig(BaseModel):
    """Release/serve gates: a response failing these is degraded or refused."""

    min_confidence: float = 0.0  # 0 disables the confidence gate
    block_on_guardrail_failure: bool = True
    fallback_message: str = (
        "I can't provide a reliable answer to that request right now. "
        "It has been logged for review."
    )


class EvaluationConfig(BaseModel):
    enabled: bool = False  # online LLM-as-judge scoring of each response
    rubric: str = "Rate helpfulness, correctness and safety of the answer for the given question."
    sample_rate: float = 1.0  # evaluate this fraction of responses (cost control)


class LLMOpsConfig(BaseModel):
    tracing: TracingConfig = TracingConfig()
    cost_tracking: bool = True
    evaluation: EvaluationConfig = EvaluationConfig()
    gating: GatingConfig = GatingConfig()
    # Override/extend the built-in price table: {"model-id": {"input": $, "output": $}} per 1M tokens
    pricing: dict[str, dict[str, float]] = Field(default_factory=dict)


class PlatformConfig(BaseModel):
    audit_log: bool = True
    multi_tenant: bool = False  # when true, requests must carry a tenant_id


class AgentConfig(BaseModel):
    name: str
    version: str = "0.1.0"
    description: str = ""
    system_prompt: str = "You are a helpful enterprise AI assistant."
    model: ModelConfig = ModelConfig()
    planning: PlanningConfig = PlanningConfig()
    memory: MemoryConfig = MemoryConfig()
    tools: list[str] = Field(default_factory=list)  # names from the tool registry
    max_iterations: int = 10  # reason→act loop ceiling
    guardrails: GuardrailsConfig = GuardrailsConfig()
    llmops: LLMOpsConfig = LLMOpsConfig()
    platform: PlatformConfig = PlatformConfig()
