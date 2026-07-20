# agentic-ai-prod

**A production-grade, cloud-agnostic template for building enterprise AI agents.**

Most agent implementations are a prompt and a loop. This template ships every layer the
reference *Enterprise AI Agent Architecture* calls for — the layers teams usually skip —
as configurable, swappable components:

| # | Architecture layer | Module | What you get |
|---|--------------------|--------|--------------|
| 1 | **Inputs** | `agentic.inputs` | One normalized envelope: prompt, chat history, files, user/system context, session & tenant identity |
| 2 | **Agent Orchestration Engine** | `agentic.orchestration` | The iterative **Plan → Reason → Act → Respond** loop with native tool calling |
| — | **Tools & Integrations** | `agentic.tools` | Registry + `@tool` decorator; built-ins (time, calculator, HTTP) + your CRM/ERP/email/custom APIs |
| 3 | **Context & Memory** | `agentic.memory` | Working memory (session window), vector store/RAG (in-memory, Chroma, Qdrant), episodic long-term memory (SQLite), optional knowledge graph |
| 4 | **Response & Guardrails** | `agentic.guardrails` | Input & output pipelines: PII detection/redaction, content moderation (denylist + LLM), hallucination/grounding check, confidence scoring |
| 5 | **LLMOps** | `agentic.llmops` | End-to-end tracing (console/JSONL/OTLP) with tokens‑latency‑cost, LLM-as-a-Judge evaluation (online + offline), quality/safety gating |
| 6 | **Platform Foundation** | `agentic.platform` | API-key auth (swap for OIDC), append-only audit log, multi-tenancy, config/versioning, FinOps cost tracking |

Everything is selected in a single **`agent.yaml`** — models, memory backends, tools,
guardrails, gates. Building a new agent (support bot, document processor, research
assistant, workflow agent…) means writing a new YAML file, not new plumbing.

---

## Quick start

```bash
# 1. Install (Python 3.11+)
python -m venv .venv && source .venv/bin/activate
pip install -e ".[anthropic,openai,dev]"

# 2. Smoke-test offline — full pipeline, no API keys
pytest -q
python examples/support_agent/run.py --mock "What is the refund policy?"
python examples/multi_agent/run.py --mock          # coordinator + specialists

# 3. Run the sample agent for real — pick ANY model:

#    a) Claude (needs ANTHROPIC_API_KEY)
export ANTHROPIC_API_KEY=sk-ant-...
python examples/support_agent/run.py "Where is my order ORD-1001?"

#    b) Fully local via Ollama — no API key at all
ollama pull llama3.2 && ollama serve &
python examples/support_agent/run.py --provider openai_compatible \
    --model llama3.2 --base-url http://localhost:11434/v1 "Where is my order ORD-1001?"

#    c) OpenAI / Azure / vLLM / any OpenAI-compatible endpoint
export OPENAI_API_KEY=... OPENAI_BASE_URL=...   # base URL only for non-OpenAI
python examples/support_agent/run.py --provider openai_compatible --model gpt-4o "..."

# Same selection works via env vars (no flags): AGENT_PROVIDER / AGENT_MODEL

# 4. Serve over HTTP
export AGENTIC_CONFIG=configs/agent.example.yaml
uvicorn agentic.api.server:app --port 8000
curl -X POST localhost:8000/v1/run -H 'content-type: application/json' \
     -d '{"prompt": "What time is it?"}'
```

## Build your own agent in three steps

**1. Define tools** (skip if the built-ins suffice):

```python
from agentic.tools import tool

@tool("crm_lookup", "Look up a customer account by email.")
async def crm_lookup(email: str) -> str:
    ...  # call your real API
```

**2. Write `agent.yaml`** — copy [configs/agent.example.yaml](configs/agent.example.yaml),
which documents every knob. The essentials:

```yaml
name: my-agent
system_prompt: You are ...
model:
  provider: anthropic            # or openai_compatible (vLLM/Ollama/Azure), or mock
  model: claude-opus-4-8
tools: [crm_lookup, current_time]
memory:
  vector_store: {enabled: true, provider: qdrant, embedder: openai_compatible}
guardrails:
  input: [pii, moderation]
  output: [pii, moderation, confidence]
llmops:
  gating: {min_confidence: 0.5}
```

**3. Run it:**

```python
from agentic import Agent

agent = Agent.from_yaml("agent.yaml")
await agent.ingest([{"id": "doc1", "text": "..."}])   # optional RAG knowledge
result = await agent.run("...", session_id="s1", user_id="u1")
print(result.text, result.confidence, result.cost_usd)
```

## Deployment (any cloud, on-prem, air-gapped)

The image is 12-factor: all deployment concerns are environment variables, all agent
behaviour is the mounted YAML. The same container runs on AWS/GCP/Azure/K8s/bare metal.

```bash
docker compose -f docker/docker-compose.yml up --build   # agent + Qdrant
```

For fully offline/air-gapped stacks: point `provider: openai_compatible` at a local
vLLM or Ollama server (`OPENAI_BASE_URL`), use the `qdrant` or `chroma` vector store,
and the `hashing` or a locally-served embedder. No external calls remain.

## Extending

Every surface is a registry — add a backend without touching core code:

```python
from agentic.llm.base import LLMProvider, llm_registry

@llm_registry.register("bedrock")
class BedrockProvider(LLMProvider):
    async def generate(self, messages, system=None, tools=None): ...
```

The same pattern applies to `vector_store_registry`, `embedder_registry`,
`guardrail_registry`, `tool_registry`, and `knowledge_graph_registry`.

## Documentation

| Document | Read it for |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Diagram → code mapping, request lifecycle, design principles |
| [docs/CAPABILITIES.md](docs/CAPABILITIES.md) | **What it can do and how mature each part is** — capability matrix, honest maturity statement, enterprise fit, multi-agent approach, extension surface |
| [docs/USAGE.md](docs/USAGE.md) | **Structured script cookbook** — CLI/Python/HTTP recipes, creating agents, multi-agent composition, key & endpoint management, failover pattern, offline evals, reading traces |
| [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | **On-prem/air-gapped deployment, scalability, reliability** — K8s sketch, failure behaviour table, security posture, production hardening checklist |

## Repository layout

```
configs/                reference agent.yaml (documents every option)
docker/                 Dockerfile + docker-compose (agent + Qdrant)
docs/                   architecture, capabilities, usage cookbook, deployment
examples/support_agent  sample agent: RAG knowledge + custom tool + CLI
examples/multi_agent    coordinator + specialist agents (agent-as-tool pattern)
src/agentic/            the framework (layers 1–6, see table above)
tests/                  offline end-to-end tests (mock provider, no keys)
```
