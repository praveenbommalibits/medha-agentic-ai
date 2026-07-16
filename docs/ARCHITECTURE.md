# Architecture

This template implements the **Enterprise AI Agent Architecture** end-to-end:
Inputs → Orchestration (Plan/Reason/Act/Respond) → Context & Memory → Response &
Guardrails → LLMOps → Platform Foundation. This document maps every diagram
component to code and walks through one request's lifecycle.

## Component map

| Diagram component | Code | Notes |
|---|---|---|
| **1. Inputs** — user prompt, chat history, system prompt, user/system context, files, APIs | [`inputs/models.py`](../src/agentic/inputs/models.py) `AgentInput` | System prompt lives in `agent.yaml`; every other input rides the envelope. Any channel (HTTP, CLI, queue) constructs the same object. |
| **2. Orchestration engine** — Plan → Reason → Act → Respond loop | [`orchestration/engine.py`](../src/agentic/orchestration/engine.py) `AgentEngine` | Plan = optional dedicated LLM call; Reason = model call with context+tools; Act = tool execution with error capture; Respond = guardrails → gate → memory persist. `max_iterations` bounds the loop. |
| **Tools & integrations** — calendar, CRM/ERP, KB, email, payments, custom APIs | [`tools/base.py`](../src/agentic/tools/base.py), [`tools/builtin.py`](../src/agentic/tools/builtin.py) | `@tool` decorator → JSON-schema spec → native tool calling on every provider. Failures return `is_error` results so the model can recover. |
| **3a. Working memory** (short-term) | [`memory/working.py`](../src/agentic/memory/working.py) | Sliding message window + per-run context vars; never splits a tool-call turn from its results. |
| **3b. Vector store (RAG)** | [`memory/vector/`](../src/agentic/memory/vector/) | `VectorStore` + `Embedder` abstractions. Backends: `in_memory`, `chroma`, `qdrant`. Embedders: `hashing` (offline), `openai_compatible` (incl. local servers). |
| **3c. Knowledge graph** (optional) | [`memory/knowledge_graph.py`](../src/agentic/memory/knowledge_graph.py) | Triple-store interface + in-memory impl; swap in Neo4j/Neptune behind the same API. |
| **3d. Long-term memory** (episodic) | [`memory/episodic.py`](../src/agentic/memory/episodic.py) | SQLite episodes (prompt, response, outcome, decisions); recent episodes are recalled into new runs. |
| **4. Response & guardrails** — safety/policy, moderation, PII, hallucination check, confidence | [`guardrails/`](../src/agentic/guardrails/) | Ordered pipelines on input *and* output. Verdicts: allow / redact / flag / block. LLM-judge escalation available for moderation, grounding, confidence. |
| **5a. Observability & tracing** | [`llmops/tracing.py`](../src/agentic/llmops/tracing.py) | One trace per run, spans per phase, token/latency/cost rollups. Exporters: console, JSONL, OTLP (OpenTelemetry). |
| **5b. Evaluation (LLM-as-a-Judge)** | [`llmops/evaluation.py`](../src/agentic/llmops/evaluation.py) | Quality/relevance/correctness/safety/faithfulness scores. Online (sampled live traffic) and offline (`evaluate_dataset` for release regression). |
| **5c. Diagnostics** | traces + audit log | Root-cause data: every span carries the phase, stop reason, tool errors, guardrail verdicts and judge reasons. |
| **5d. Gating** | [`llmops/gating.py`](../src/agentic/llmops/gating.py) | Serve/refuse decision from guardrail reports + confidence threshold. The same structure gates releases when fed offline eval scores. |
| **5e. Release & deploy** | `agent.yaml` versioning + offline evals | Agent config is a versioned artifact; prompt/model/RAG/tool changes are YAML diffs reviewed like code. |
| **6. Platform foundation** — security, privacy, audit, model mgmt, cost, monitoring, multi-tenant, scale | [`platform/`](../src/agentic/platform/), [`llmops/cost.py`](../src/agentic/llmops/cost.py), [`config/`](../src/agentic/config/) | API-key auth (replaceable dependency), JSONL audit trail, contextvar tenancy + namespacing, price-table FinOps, stateless FastAPI service (horizontal scale). |

## Request lifecycle

```
POST /v1/run ──► auth (platform) ──► AgentInput (inputs)
  │
  ├─ 1. INPUT GUARDRAILS        pii / moderation … may redact or block
  ├─ 2. MEMORY RETRIEVE         vector search + episodic recall + attachments + caller context
  ├─ 3. PLAN                    optional decomposition call
  ├─ 4. REASON ⇄ ACT            model call ⇄ tool execution, ≤ max_iterations
  ├─ 5. OUTPUT GUARDRAILS       pii / moderation / hallucination / confidence
  ├─ 6. GATE                    serve, or replace with fallback_message
  ├─ 7. EVALUATE (sampled)      LLM-as-judge scores stored on the trace
  └─ 8. PERSIST                 episodic memory + audit log + trace export
  │
  └──► AgentResult {text, outcome, confidence, usage, cost, trace, reports}
```

Every numbered step is a span on the run's trace; the audit log records request
received / tool executed / request completed events with guardrail flags and cost.

## Design principles

1. **Configuration over code.** `agent.yaml` is the agent. The engine, guardrails and
   ops layers are generic; nothing in `src/agentic` knows about your domain.
2. **Registries everywhere.** Providers, stores, embedders, tools, guardrails are
   resolved by name. Extending = one class + one decorator.
3. **Fail visible, not silent.** Tool errors go back to the model as error results;
   guardrail verdicts, gate decisions and judge scores all land in the trace and
   audit log. Nothing is swallowed.
4. **Offline-first testing.** The `mock` provider + `hashing` embedder + `in_memory`
   store run the *entire* pipeline with zero network — CI never needs credentials.
5. **Cloud-agnostic.** Env-var configuration, single container, no cloud SDKs in core.
   Air-gapped = local vLLM/Ollama + Qdrant/Chroma; nothing else changes.
