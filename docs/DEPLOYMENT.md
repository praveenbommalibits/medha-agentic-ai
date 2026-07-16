# Deployment, Scalability & Reliability

How to run this in production — on-prem, private cloud, or public cloud — and
what its scaling and failure characteristics actually are.

---

## 1. Deployment model

The service is **12-factor and stateless**:

- All *deployment* concerns are environment variables (keys, endpoints, exporter,
  data dir). All *agent behaviour* is the mounted `agent.yaml`.
- One container image runs unchanged on Kubernetes, ECS, Cloud Run, Nomad, plain
  Docker, or bare metal — there are no cloud SDKs in the core.
- Durable state lives outside the process: vector DB, episodic DB, audit/trace
  files. Kill and reschedule pods freely.

```
                        ┌────────────────────────────┐
   clients ──► LB/API ──►  agent replicas (FastAPI)  │──► LLM endpoint(s)
   gateway              │  stateless, N pods          │    (Anthropic cloud OR
                        └──────┬───────────┬─────────┘     in-cluster vLLM)
                               │           │
                        Qdrant/Chroma   episodic DB     audit/traces →
                        (RAG)           (SQLite/PG)     log collector / OTLP
```

### Quick starts

```bash
# Single host
docker compose -f docker/docker-compose.yml up --build     # agent + Qdrant

# Bare process (systemd/supervisor)
AGENTIC_CONFIG=agents/prod.yaml uvicorn agentic.api.server:app \
    --host 0.0.0.0 --port 8000 --workers 4
```

### Kubernetes sketch

```yaml
apiVersion: apps/v1
kind: Deployment
metadata: {name: support-agent}
spec:
  replicas: 3
  selector: {matchLabels: {app: support-agent}}
  template:
    metadata: {labels: {app: support-agent}}
    spec:
      containers:
        - name: agent
          image: registry.internal/agentic-ai-prod:0.1.0
          ports: [{containerPort: 8000}]
          env:
            - {name: AGENTIC_CONFIG, value: /config/agent.yaml}
            - {name: QDRANT_URL, value: http://qdrant:6333}
            - {name: AGENTIC_TRACE_EXPORTER, value: otlp}
            - name: ANTHROPIC_API_KEY
              valueFrom: {secretKeyRef: {name: llm-keys, key: anthropic}}
            - name: AGENTIC_API_KEYS
              valueFrom: {secretKeyRef: {name: agent-auth, key: api-keys}}
          volumeMounts: [{name: agent-config, mountPath: /config}]
          readinessProbe: {httpGet: {path: /v1/health, port: 8000}}
          livenessProbe:  {httpGet: {path: /v1/health, port: 8000}}
      volumes:
        - name: agent-config
          configMap: {name: support-agent-config}   # agent.yaml lives in a ConfigMap
```

The agent definition being a ConfigMap means prompt/model/guardrail changes are
GitOps-promotable and instantly rollback-able (`kubectl rollout undo`).

### One deployment per agent

Run each agent as its own deployment (own YAML, own replicas, own scaling).
Agents are cheap processes; isolation per agent keeps blast radius, cost
attribution, and scaling independent.

---

## 2. On-prem & air-gapped

Full sovereignty stack, no external calls:

| Component | On-prem choice |
|---|---|
| LLM | vLLM (or Ollama/TGI) serving open weights (Qwen, Llama, Mistral) on your GPUs — `provider: openai_compatible`, `base_url` to the in-cluster service |
| Embeddings | Local embedding server (BGE/E5 via vLLM or TEI) — `embedder: openai_compatible` |
| Vector DB | Qdrant (self-hosted, clusterable) or Chroma (single node) |
| Episodic | SQLite (single node) → Postgres (multi-replica) |
| Observability | OTLP → your in-cluster collector (Grafana/Jaeger); JSONL → your SIEM |
| Images | Build once, mirror into your private registry; `pip download` for wheel mirroring |

GPU capacity planning is dominated by the LLM server, not this framework — the
agent layer adds negligible CPU/memory per request next to inference.

---

## 3. Scalability characteristics

| Dimension | How it scales | Notes |
|---|---|---|
| Request throughput | Horizontally — add replicas | Process is async (FastAPI/uvicorn); each worker overlaps many in-flight requests because time is dominated by awaiting the LLM |
| Real bottleneck | The LLM endpoint | Cloud: provider rate limits (raise tier, or spread across endpoints with a routing provider — USAGE.md §8). Self-hosted: GPU throughput; scale vLLM replicas behind a service |
| Vector search | Qdrant scales horizontally (shards/replicas) | Chroma/in-memory are single-node by design — dev/small corpora |
| Episodic memory | SQLite = per-node | Swap to Postgres (2-method interface) when recall must be consistent across replicas. If you don't use episodic recall, disable it and skip this entirely |
| Sessions | No affinity needed | Working memory is rebuilt per request from the envelope + stores; any replica can serve any turn |
| Multi-tenant | Namespaced collections + tenant-tagged audit | For hard isolation run per-tenant deployments — cheap, since agents are just config |

**Concurrency inside a run:** tool calls within one turn execute sequentially
(deliberate — simpler audit ordering). Parallel tool fan-out is a contained
change in `engine.py` if a workload needs it.

---

## 4. Reliability & failure behaviour

Designed so that partial failures degrade, they don't cascade:

| Failure | Behaviour |
|---|---|
| Tool raises / times out | Caught, returned to the model as an error result — the model retries differently, works around it, or explains. Never crashes the run. Timeouts are the tool author's job (built-in `http_get` carries one). |
| LLM endpoint transient error (429/5xx) | Provider SDKs retry with backoff automatically. Hard outage: exception → HTTP 5xx to caller, `request.error` audit event — or use the failover provider (USAGE.md §8) to ride through on a second backend. |
| Judge model unavailable | Judge-based guardrails degrade to `flag`/skip with the reason recorded; the primary answer path stays up. |
| Runaway agent loop | Impossible by construction — `max_iterations` bounds every run; hitting it returns a truthful "step limit" outcome, traced as `max_iterations`. |
| Low-quality answer | The gate refuses and serves the configured fallback message — a *controlled* degradation path for correctness, not just availability. |
| Guardrail block | Same controlled path; the block reason lands in trace + audit. |
| Pod death mid-request | Caller gets a connection error and retries (runs are idempotent-safe: episodic write happens once at the end); no state is corrupted. |
| Disk full (audit/traces) | Writes fail loudly in logs; mount adequate volumes and ship logs off-node. For hard compliance, treat audit shipping as part of your log pipeline SLO. |

**Reliability of answers** — the part most frameworks skip — is first-class:
grounding checks against retrieved context, confidence thresholds, sampled
LLM-judge scoring of live traffic, and an offline eval gate for releases
(USAGE.md §11). Uptime without answer quality is not reliability for an agent.

### What to monitor (all present in traces/audit today)

- `outcome` distribution (completed / blocked / max_iterations / error) — spikes
  in `blocked` mean guardrails or gate need tuning; in `error`, an integration broke
- p95 `duration_ms` and per-span latency (is it the LLM, a tool, or retrieval?)
- `cost_usd` per request and per day (FinOps drift)
- guardrail flag rates per guardrail (PII volume, moderation hits)
- judge `overall` score trend where online evaluation is enabled

---

## 5. Security posture

- **Secrets:** environment-only; inject from your secret manager (K8s Secrets,
  Vault, cloud SM). Nothing secret ever belongs in `agent.yaml` — `${ENV}`
  interpolation exists precisely so YAML stays committable.
- **Inbound auth:** constant-time API-key check; multiple active keys enable
  zero-downtime rotation. Swap the single FastAPI dependency for OIDC/JWT/mTLS
  to integrate your IdP (Entra ID, Keycloak). Terminate TLS at your
  gateway/mesh as usual.
- **Egress control:** with the on-prem stack, the pod needs zero egress — enforce
  it with NetworkPolicy. With cloud LLMs, allow only the provider endpoints.
- **Tool blast radius:** tools are the agent's hands — scope their credentials
  minimally, and keep destructive operations behind their own confirmation
  logic inside the tool until first-class human-in-the-loop lands.
- **Audit:** append-only JSONL with every prompt outcome, tool call, guardrail
  flag and cost; ship to SIEM / WORM storage per your retention policy.
- **Container:** runs as non-root user, slim base image, health-checked.

---

## 6. Production hardening checklist

Before a regulated or customer-facing launch:

- [ ] Replace API-key auth with your IdP (one dependency function)
- [ ] Swap regex PII for Presidio/DLP if you handle regulated PII (one guardrail class)
- [ ] Move episodic memory to Postgres if running multiple replicas with recall
- [ ] Pin model IDs and pricing table; set `min_confidence` from a measured baseline
- [ ] Wire OTLP traces + audit shipping into your observability/SIEM stack
- [ ] Add the failover provider (or per-provider rate-limit routing) if you have a hard availability SLO
- [ ] Run the offline eval gate in CI on every `agent.yaml` change
- [ ] Load-test against *your* LLM endpoint quota — that's the ceiling, not the framework
