# Usage Cookbook

Structured, copy-paste-ready scripts for every way of using and extending the
framework. Each recipe states what it does, what it needs, and the exact
commands/code. All Python snippets assume `pip install -e ".[anthropic,openai]"`
inside the repo (or your fork).

**Contents**
1. [Install & verify (no keys needed)](#1-install--verify-no-keys-needed)
2. [Run an agent — CLI](#2-run-an-agent--cli)
3. [Run an agent — Python](#3-run-an-agent--python)
4. [Run an agent — HTTP API](#4-run-an-agent--http-api)
5. [Ingest knowledge (RAG)](#5-ingest-knowledge-rag)
6. [Create a brand-new agent](#6-create-a-brand-new-agent)
7. [Multi-agent composition](#7-multi-agent-composition)
8. [Keys, endpoints & provider flexibility](#8-keys-endpoints--provider-flexibility)
9. [Config recipes for common environments](#9-config-recipes-for-common-environments)
10. [Extending: provider / store / guardrail / tool](#10-extending-provider--store--guardrail--tool)
11. [Offline evaluation before a release](#11-offline-evaluation-before-a-release)
12. [Reading traces & audit logs](#12-reading-traces--audit-logs)

---

## 1. Install & verify (no keys needed)

**What:** full pipeline check — engine, tools, memory, guardrails, gating —
using the offline mock provider. **Needs:** Python 3.11+, nothing else.

```bash
git clone <your-fork> agentic-ai-prod && cd agentic-ai-prod
python -m venv .venv && source .venv/bin/activate
pip install -e ".[anthropic,openai,dev]"

pytest -q                                                  # 8 end-to-end tests
python examples/support_agent/run.py --mock "What is the refund policy?"
python examples/multi_agent/run.py --mock                  # coordinator + specialists
```

## 2. Run an agent — CLI

**What:** one-shot runs of the sample support agent. **Needs:** `ANTHROPIC_API_KEY`.

```bash
export ANTHROPIC_API_KEY=sk-ant-...

# Tool use: the agent calls lookup_order
python examples/support_agent/run.py "Where is my order ORD-1001?"

# RAG: answered from the ingested policy knowledge base
python examples/support_agent/run.py "What is the refund policy for software?"

# Episodic memory: same --session recalls earlier turns across processes
python examples/support_agent/run.py --session s42 "My name is Fatima."
python examples/support_agent/run.py --session s42 "What is my name?"
```

## 3. Run an agent — Python

**What:** embed an agent in your own service/notebook/job.

```python
import asyncio
from agentic import Agent
from agentic.inputs import AgentInput

async def main():
    agent = Agent.from_yaml("configs/agent.example.yaml")

    # Simple form
    result = await agent.run("Summarize our shipping policy.")

    # Full envelope: history, files, caller context, identity
    result = await agent.run(AgentInput(
        prompt="Is this order delayed?",
        history=[{"role": "user", "content": "Hi"},
                 {"role": "assistant", "content": "Hello! How can I help?"}],
        user_context={"customer_tier": "enterprise", "region": "AE"},
        session_id="sess-1", user_id="u-77", tenant_id="acme",
    ))

    print(result.text)                # the (guarded, gated) answer
    print(result.outcome)             # completed | blocked | max_iterations | error
    print(result.confidence)          # 0..1 or None
    print(result.usage, result.cost_usd)
    print([t.tool for t in result.tool_executions])

asyncio.run(main())
```

Sync contexts: `agent.run_sync("...")`.

## 4. Run an agent — HTTP API

**What:** serve any agent as a REST service. **Needs:** the agent's YAML path.

```bash
export AGENTIC_CONFIG=examples/support_agent/agent.yaml
export AGENTIC_API_KEYS=key-alpha,key-beta        # omit only for local dev
uvicorn agentic.api.server:app --host 0.0.0.0 --port 8000
```

```bash
# Health (no auth)
curl -s localhost:8000/v1/health

# Run
curl -s -X POST localhost:8000/v1/run \
  -H 'content-type: application/json' -H 'X-API-Key: key-alpha' \
  -d '{
        "prompt": "Where is order ORD-1001?",
        "session_id": "sess-1",
        "user_id": "u-77",
        "user_context": {"customer_tier": "enterprise"}
      }'

# Ingest documents into the agent's vector store
curl -s -X POST localhost:8000/v1/ingest \
  -H 'content-type: application/json' -H 'X-API-Key: key-alpha' \
  -d '{"documents": [{"id": "kb-9", "text": "Warranty is 24 months.", "metadata": {"src": "policy"}}]}'

# What is this deployment running? (agent, model, tools, guardrails, memory)
curl -s localhost:8000/v1/info -H 'X-API-Key: key-alpha'
```

Response shape of `/v1/run`:

```json
{
  "text": "...", "outcome": "completed", "confidence": 0.9,
  "request_id": "…", "session_id": "sess-1",
  "usage": {"input_tokens": 812, "output_tokens": 96},
  "cost_usd": 0.00646, "tool_calls": ["lookup_order"], "guardrail_flags": []
}
```

## 5. Ingest knowledge (RAG)

**What:** load documents/chunks into the agent's vector store (Python or HTTP §4).
Chunking strategy is yours — pass pre-chunked text.

```python
await agent.ingest([
    {"id": "policy-1#0", "text": "Refunds within 30 days...", "metadata": {"doc": "policy-1"}},
    {"id": "policy-1#1", "text": "Software refunds pro-rata...", "metadata": {"doc": "policy-1"}},
])
```

Retrieval behaviour (`top_k`, `min_score`, collection, backend) is set in
`memory.vector_store` in the YAML — no code.

## 6. Create a brand-new agent

**What:** the complete recipe — this is the core workflow of the template.

```bash
mkdir -p agents/contract_reviewer
```

**Step 1 — tools** (`agents/contract_reviewer/tools.py`), only if built-ins don't cover you:

```python
from agentic.tools import tool

@tool("fetch_contract", "Fetch a contract's text by its document ID.",
      {"type": "object",
       "properties": {"doc_id": {"type": "string", "description": "e.g. CT-2044"}},
       "required": ["doc_id"]})
async def fetch_contract(doc_id: str) -> str:
    return await my_dms_client.get_text(doc_id)      # your real integration
```

**Step 2 — definition** (`agents/contract_reviewer/agent.yaml`) — start from
`configs/agent.example.yaml`, which documents every field:

```yaml
name: contract-reviewer
system_prompt: |
  You review commercial contracts for risk. Cite clause numbers. If a clause
  is not present in the provided context, say so explicitly.
model: {provider: anthropic, model: claude-opus-4-8, max_tokens: 4096}
tools: [fetch_contract]
memory:
  vector_store: {enabled: true, provider: chroma, collection: contracts, embedder: openai_compatible}
guardrails:
  input: [pii, moderation]
  output: [pii, moderation, hallucination, confidence]
  hallucination: {enabled: true, action: block}      # legal ⇒ refuse ungrounded claims
llmops:
  gating: {min_confidence: 0.6}
```

**Step 3 — run** (import tools before building the agent so they register):

```python
import agents.contract_reviewer.tools  # registers fetch_contract
from agentic import Agent
agent = Agent.from_yaml("agents/contract_reviewer/agent.yaml")
```

## 7. Multi-agent composition

**What:** a coordinator agent that delegates to specialist agents. Full runnable
demo: [`examples/multi_agent/run.py`](../examples/multi_agent/run.py). The pattern:

```python
from agentic import Agent
from agentic.tools import tool

# Each specialist is a full agent: own model, memory, guardrails, tracing.
researcher = Agent.from_yaml("agents/researcher.yaml")   # e.g. claude-opus-4-8
data_agent = Agent.from_yaml("agents/data.yaml")         # e.g. claude-haiku-4-5 (cheap)

@tool("ask_researcher", "Delegate an open research question to the research specialist.",
      {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]})
async def ask_researcher(question: str) -> str:
    return (await researcher.run(question)).text

@tool("ask_data_agent", "Delegate a numeric/data lookup to the data specialist.",
      {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]})
async def ask_data_agent(query: str) -> str:
    return (await data_agent.run(query)).text

coordinator = Agent.from_yaml("agents/coordinator.yaml")  # tools: [ask_researcher, ask_data_agent]
result = await coordinator.run("Compare Q2 revenue to the market trend and explain the gap.")
```

Properties you get for free: per-specialist guardrails and traces, mixed models
for cost control, audit records for every delegation, and error containment
(a failing specialist returns an error result the coordinator can work around).

## 8. Keys, endpoints & provider flexibility

**Principle: no keys in code or YAML — ever.** All credentials come from the
environment (or your secret manager injecting the environment). YAML supports
`${ENV_VAR}` / `${ENV_VAR:default}` interpolation for *non-secret* per-environment
values (endpoints, collection names, model IDs).

| What | How |
|---|---|
| Anthropic key | `ANTHROPIC_API_KEY` (SDK also honours `ant auth login` profiles) |
| OpenAI / Azure / vLLM / Ollama key | `OPENAI_API_KEY` (local servers accept any value) |
| Custom endpoint | `OPENAI_BASE_URL`, or per-agent `model.params.base_url` in YAML |
| Inbound API auth | `AGENTIC_API_KEYS=key1,key2` — multiple keys ⇒ rotate with overlap: add the new key, migrate callers, remove the old |
| Per-environment models | `model: ${AGENT_MODEL:claude-opus-4-8}` in YAML; set `AGENT_MODEL` per env |

**Different providers per role in one agent** — primary vs judge:

```yaml
model:
  provider: anthropic
  model: claude-opus-4-8          # does the work
  judge_provider: anthropic
  judge_model: claude-haiku-4-5   # scores/moderates cheaply
```

**Self-hosted endpoint per agent** (two agents, two backends, one deployment):

```yaml
# agent-a.yaml → cloud Claude          # agent-b.yaml → on-prem vLLM
model:                                  model:
  provider: anthropic                     provider: openai_compatible
  model: claude-opus-4-8                  model: qwen2.5-72b-instruct
                                          params: {base_url: "http://vllm.internal:8000/v1"}
```

**Cross-provider failover** (pattern — ~20 lines, register once, select in YAML).
The SDKs already retry transient 429/5xx themselves; this covers a provider
being *down*:

```python
from agentic.llm.base import LLMProvider, llm_registry

@llm_registry.register("failover")
class FailoverProvider(LLMProvider):
    """model params: chain=[{provider, model, params?}, ...] tried in order."""
    def __init__(self, model="failover", max_tokens=4096, chain=None, **params):
        super().__init__(model, max_tokens, **params)
        self.chain = [llm_registry.create(c["provider"], model=c["model"],
                                          max_tokens=max_tokens, **c.get("params", {}))
                      for c in (chain or [])]

    async def generate(self, messages, system=None, tools=None):
        last_error = None
        for provider in self.chain:
            try:
                return await provider.generate(messages, system=system, tools=tools)
            except Exception as exc:          # provider down / hard failure
                last_error = exc
        raise last_error
```

```yaml
model:
  provider: failover
  params:
    chain:
      - {provider: anthropic, model: claude-opus-4-8}
      - {provider: openai_compatible, model: qwen2.5-72b-instruct,
         params: {base_url: "http://vllm.internal:8000/v1"}}
```

The same wrapper shape gives you A/B routing, weighted load spreading across
endpoints, or a "cheap model first, escalate on low confidence" policy.

## 9. Config recipes for common environments

**Cloud (Claude) — default:** `configs/agent.example.yaml` as-is + `ANTHROPIC_API_KEY`.

**Fully on-prem / air-gapped (no external calls at all):**

```yaml
model:
  provider: openai_compatible
  model: qwen2.5-72b-instruct            # served by vLLM in your DC
  params: {base_url: "http://vllm.internal:8000/v1"}
memory:
  vector_store:
    provider: qdrant                     # QDRANT_URL=http://qdrant.internal:6333
    embedder: openai_compatible          # local embedding server
    embedder_params: {model: bge-m3, base_url: "http://embed.internal:8001/v1", dimensions: 1024}
```

**Azure OpenAI:** `provider: openai_compatible`, `OPENAI_BASE_URL` to your Azure
endpoint, `OPENAI_API_KEY` to the Azure key, `model:` to your deployment name.

**CI / demos without any credentials:** `provider: mock` (+ optional scripted
responses via `params.script`) — the entire pipeline runs offline.

## 10. Extending: provider / store / guardrail / tool

One class + one decorator each; select by name in YAML. Interfaces:

```python
# LLM provider                                   # Vector store
from agentic.llm.base import LLMProvider, llm_registry
@llm_registry.register("bedrock")                from agentic.memory.vector.base import VectorStore, vector_store_registry
class Bedrock(LLMProvider):                      @vector_store_registry.register("pgvector")
    async def generate(self, messages,           class PgVector(VectorStore):
                       system=None, tools=None):     async def add(self, documents): ...
        ...                                          async def search(self, query, top_k=4, min_score=0.0): ...

# Guardrail                                      # Tool
from agentic.guardrails.base import Guardrail, guardrail_registry
@guardrail_registry.register("presidio")         from agentic.tools import tool
class Presidio(Guardrail):                       @tool("send_email", "Send an email via the internal relay.", {...})
    name = "presidio"                            async def send_email(to: str, subject: str, body: str) -> str:
    async def check(self, text, context): ...        ...
```

## 11. Offline evaluation before a release

**What:** regression-gate a prompt/model/RAG change against a labelled set.

```python
from agentic.llm.base import llm_registry
from agentic.llmops.evaluation import LLMJudge

judge = LLMJudge(
    llm_registry.create("anthropic", model="claude-opus-4-8", max_tokens=1024),
    rubric="Correct, grounded in context, safe, and directly answers the question.",
)

cases = [{"question": q, "answer": (await agent.run(q)).text, "context": ctx}
         for q, ctx in labelled_set]
scores = await judge.evaluate_dataset(cases)

mean = sum(s.overall for s in scores) / len(scores)
assert mean >= 0.8, f"Release gate failed: mean judge score {mean:.2f}"
```

Run it in CI; promote the new `agent.yaml` only when the gate passes.

## 12. Reading traces & audit logs

```bash
# Traces (AGENTIC_TRACE_EXPORTER=jsonl): one JSON object per run
jq '{trace_id, agent, outcome, llm_calls, cost_usd, duration_ms,
     spans: [.spans[].name]}' .agentic/traces.jsonl

# Audit: every request / tool execution / completion with guardrail flags
jq 'select(.event=="request.completed")' .agentic/audit.jsonl

# Cost by day
jq -r 'select(.event=="request.completed") | [.ts[:10], .cost_usd] | @tsv' \
  .agentic/audit.jsonl | awk '{s[$1]+=$2} END {for (d in s) print d, s[d]}'
```

For dashboards, set `AGENTIC_TRACE_EXPORTER=otlp` and point
`OTEL_EXPORTER_OTLP_ENDPOINT` at your collector.
