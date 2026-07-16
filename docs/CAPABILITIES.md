# Capabilities & Maturity

An honest assessment of what this framework does today, how production-ready each
component is, and where it fits in an enterprise landscape. Read this before
adopting it — the goal is that you know exactly what you can build on and what
you should harden or extend for your specific compliance and scale requirements.

---

## 1. What this is

**A framework, delivered as a template.** The `src/agentic` package is a real,
tested framework (typed interfaces, registries, an orchestration engine, ops
layers). The repository around it is a template: you fork/copy it, add your
tools and `agent.yaml` files, and ship it as your own service. You own the code —
there is no vendor lock-in, no external control plane, no phone-home.

**Who it's for:** teams that need agents inside their own security boundary —
banking, government, healthcare, legal, and any enterprise where "send our data
to a SaaS agent platform" is not an option. It is deliberately dependency-light
(6 required packages) so security review is tractable.

**What it is not:** a hosted platform, a UI product, or a research playground.
There is no drag-and-drop builder and no built-in chat frontend — it's a backend
engineers build on.

---

## 2. Capability matrix

| Capability | Status | Detail |
|---|---|---|
| **Single-agent creation (any domain)** | ✅ Ready | Any agent = one YAML + optional tools file. Support bots, document Q&A/RAG, workflow agents, data-lookup agents, text processors — all proven by the same engine. |
| **Multi-agent composition** | ✅ Ready (pattern) | Agents compose via the *agent-as-tool* pattern — a coordinator delegates to specialist agents through the normal tool interface, each with its own model, memory, and guardrails. Working demo: [`examples/multi_agent/`](../examples/multi_agent/). No separate "multi-agent runtime" is needed; see §5. |
| **Plan → Reason → Act → Respond loop** | ✅ Ready | Optional planning call, bounded reason/act iterations, native tool calling on every provider, tool errors surfaced to the model for recovery. |
| **Model flexibility** | ✅ Ready | Anthropic (default), any OpenAI-compatible endpoint (OpenAI, Azure OpenAI, **vLLM, Ollama, TGI** — i.e. self-hosted Qwen/Llama/Mistral), deterministic mock for CI. New providers: one class + one decorator. Separate judge model configurable (e.g. Opus agent + Haiku judge for cost). |
| **RAG / vector memory** | ✅ Ready | In-memory (dev), ChromaDB (single-node persistent), Qdrant (production, self-hostable, HA). Pluggable embedders incl. local embedding servers. Per-agent collections; tenant namespacing helper. |
| **Episodic (long-term) memory** | ✅ Ready | SQLite-backed; recalls prior interactions per session/user into new runs. Interface is small — reimplement against Postgres for multi-replica deployments (see §6). |
| **Knowledge graph memory** | 🟡 Interface + reference impl | In-memory triple store proves the interface; production use requires plugging Neo4j/Neptune/FalkorDB behind it. Disabled by default. |
| **Guardrails — PII** | 🟡 Solid, harden for regulated PII | Regex engine covering email/phone/card/IBAN/SSN/IP with redact/block/flag modes, applied on **input and output**. For regulated regimes, swap in Microsoft Presidio or a DLP service behind the same 20-line interface. |
| **Guardrails — moderation** | 🟡 Solid baseline | Denylist always; LLM-judge escalation optional. Enterprises with policy engines (e.g. OPA, vendor moderation APIs) plug them in as a `Guardrail`. |
| **Guardrails — hallucination/grounding** | ✅ Ready (judge-based) | LLM-judge verifies answers against retrieved context; flag or block. Requires a judge model; cost scales with usage — sample accordingly. |
| **Confidence scoring + gating** | ✅ Ready | Heuristic (free) or LLM-judge confidence on every response; configurable threshold refuses low-confidence answers with a fallback message. |
| **Tracing & observability** | ✅ Ready | Per-run traces with per-phase spans, tokens, latency, cost. Console/JSONL/OTLP (OpenTelemetry → Grafana/Datadog/Jaeger/anything). |
| **Evaluation (LLM-as-a-Judge)** | ✅ Ready | Online sampled scoring of live traffic + offline dataset harness for pre-release regression gating. |
| **Cost / FinOps** | ✅ Ready | Per-request cost from a configurable price table (override per model, incl. amortized rates for self-hosted). Rolled into traces and audit log. |
| **Audit & compliance** | ✅ Ready | Append-only JSONL: every request, tool execution, guardrail flag, outcome, cost. SIEM-shippable. Point at write-once storage for WORM requirements. |
| **Multi-tenancy** | 🟡 Foundational | Tenant identity flows through requests, memory namespacing, and audit records; enforcement (tenant required) is a switch. Hard isolation (per-tenant collections/DBs/quotas) is yours to wire using the provided `namespaced()` helper. |
| **AuthN/AuthZ** | 🟡 Baseline | API-key auth with constant-time comparison, designed as a swappable FastAPI dependency — replace with your OIDC/JWT/mTLS in one function. No RBAC built in (deliberate: enterprises already have IdPs). |
| **Serving** | ✅ Ready | Stateless FastAPI + uvicorn, health endpoint, Docker/compose. Scale horizontally behind any load balancer (see DEPLOYMENT.md). |
| **Streaming responses** | 🔴 Not yet | `run()` returns complete responses. SSE/token streaming is the top roadmap item; the provider interface will gain a `stream()` method. |
| **Human-in-the-loop approval** | 🔴 Not yet | Tool calls execute automatically. For gated actions (payments, sends), today you gate *inside* the tool; a first-class pause/approve state is roadmap. |
| **Provider failover / retry policy** | 🟡 Pattern documented | SDKs retry transient errors themselves; cross-provider failover is a documented 20-line wrapper (see USAGE.md §8), not yet built-in config. |

Legend: ✅ production-usable as shipped · 🟡 solid baseline, harden/extend per your requirements · 🔴 roadmap.

---

## 3. Maturity statement (read this honestly)

- **Architecture maturity: high.** The layering (inputs → orchestration → memory →
  guardrails → LLMOps → platform) mirrors what mature enterprise AI platforms
  converge on, and every layer is a real implementation with a typed contract and
  offline tests — not a diagram promise.
- **Code maturity: v0.1, well-structured.** ~2,500 lines of typed Python, 8
  end-to-end tests that run the entire pipeline with zero network. It has *not*
  yet accumulated years of production scar tissue. Treat it as a strong
  foundation to harden, not a battle-tested product.
- **What "enterprise-ready" means here:** the *control points* enterprises need
  (audit, guardrails on both directions, gating, cost, tenancy, on-prem
  deployment) exist and are load-bearing in the design. The *depth* behind some
  of them (PII engine, RBAC, HA episodic store) is intentionally the minimal
  correct version, because every enterprise replaces those with their own
  incumbents — the interfaces are the product.

**Bottom line:** good enough to spin up any single- or multi-agent use case today
and take it to a pilot/production for internal workloads; for regulated,
customer-facing workloads, plan a hardening pass on PII, auth, and the episodic
store (all documented, all interface-swaps).

---

## 4. Why it suits enterprises specifically

1. **Sovereignty by default.** Core has no cloud SDKs. Fully air-gapped stack =
   local vLLM/Ollama (open weights) + Qdrant/Chroma + local embedder. Zero
   external calls remain.
2. **Both directions are guarded.** Guardrails run on the prompt *before* the
   model sees it and on the answer *before* the user sees it — most templates do
   neither.
3. **Refusal is a feature.** The gate can decline to serve a low-confidence or
   policy-violating answer. Enterprises need agents that know when to say
   "escalate to a human", and that behaviour is config, not code.
4. **Everything is evidence.** Traces + audit log mean every answer can be
   reconstructed: what context was retrieved, which tools ran, which guardrails
   fired, what it cost, why it was (or wasn't) served. That is the substance of
   AI-governance frameworks (NIST AI RMF, ISO/IEC 42001) — mapping documents are
   yours to write, but the evidence trail they require is produced by default.
5. **Config is the change surface.** Prompt, model, memory, guardrail, and gate
   changes are YAML diffs — reviewable, versioned, promotable through
   dev/staging/prod like any other artifact.

---

## 5. Multi-agent: how it works here

Deliberate design choice: **no separate multi-agent runtime.** An agent is
exposed to another agent as a tool. This gives you, for free, everything tools
already have — tracing spans, audit records, error recovery, guardrails at each
agent's own boundary — and composes to any topology:

- **Coordinator → specialists** (working demo in `examples/multi_agent/`):
  a router/orchestrator agent delegates to a research agent and a data agent,
  each with its own model (mix Opus coordinator + Haiku specialists), memory,
  and guardrails.
- **Pipelines:** agent A's output feeds agent B via plain code between `run()` calls.
- **Hierarchies:** specialists can themselves have agent-tools (depth is bounded
  by each agent's own `max_iterations` — set consciously).

What you don't get yet (roadmap): parallel fan-out of sub-agents inside one
turn, shared blackboard memory between agents mid-run, and cross-agent
budget enforcement. For most enterprise workflows (route → specialize →
aggregate), the pattern above is sufficient and far easier to audit.

---

## 6. Scalability & reliability posture (summary — details in DEPLOYMENT.md)

- **Stateless service.** All request state lives in the request; durable state
  lives in the stores. Scale = add replicas behind a load balancer. No sticky
  sessions required.
- **State backends decide your ceiling.** Vector: Qdrant clusters horizontally.
  Episodic: SQLite is single-node — the one component to swap (Postgres) before
  multi-replica deployments if episodic recall must be shared across replicas.
  Audit/traces: JSONL per pod, ship with any log collector.
- **Failure containment.** Tool failures never crash a run (returned to the
  model as errors); guardrail/judge failures degrade to flags, not outages;
  every run has a bounded iteration count; the gate provides a safe fallback
  answer path.
- **Reliability of answers, not just uptime:** grounding checks, confidence
  gating, and sampled judge evaluation are how the system stays *correct* under
  load, which for agents matters as much as staying *up*.

---

## 7. Extension surface (what "spin on top of it" means)

Every one of these is a registry — implement one class, register it by name,
select it in YAML. Core never changes:

| Extend | Interface | Typical enterprise plug-in |
|---|---|---|
| LLM provider | `LLMProvider.generate()` | AWS Bedrock, Google Vertex, internal gateway |
| Vector store | `VectorStore.add()/search()` | pgvector, Elasticsearch, OpenSearch, Milvus |
| Embedder | `Embedder.embed()` | Local BGE/E5 server, Voyage, Cohere |
| Tool | `@tool` decorator | CRM, ERP, ticketing, email, payments, internal APIs |
| Guardrail | `Guardrail.check()` | Presidio, OPA policies, vendor moderation, custom compliance rules |
| Knowledge graph | `KnowledgeGraph` | Neo4j, Neptune, FalkorDB |
| Auth | one FastAPI dependency | OIDC/JWT (Entra ID, Keycloak), mTLS |
| Episodic store | `EpisodicMemory` (2 methods) | Postgres, DynamoDB, Cosmos |

Concrete copy-paste recipes for each: [USAGE.md](USAGE.md).
