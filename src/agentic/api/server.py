"""HTTP serving layer (FastAPI).

Loads the agent named by AGENTIC_CONFIG and exposes:
  POST /v1/run       — run the agent (auth via X-API-Key when configured)
  POST /v1/ingest    — load documents into the agent's vector store
  GET  /v1/health    — liveness/readiness
  GET  /v1/info      — agent name/version/components (no secrets)

Run: uvicorn agentic.api.server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from agentic import __version__
from agentic.agent import Agent
from agentic.config.settings import settings
from agentic.inputs.models import AgentInput
from agentic.platform.auth import verify_api_key

_agent: Agent | None = None


def get_agent() -> Agent:
    if _agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    return _agent


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _agent
    _agent = Agent.from_yaml(settings.config)
    yield
    _agent = None


app = FastAPI(title="agentic-ai-prod", version=__version__, lifespan=lifespan)


class RunRequest(BaseModel):
    prompt: str
    history: list[dict[str, str]] = Field(default_factory=list)
    session_id: str | None = None
    user_id: str | None = None
    tenant_id: str | None = None
    user_context: dict[str, Any] = Field(default_factory=dict)


class RunResponse(BaseModel):
    text: str
    outcome: str
    confidence: float | None = None
    request_id: str
    session_id: str
    usage: dict[str, int]
    cost_usd: float
    tool_calls: list[str]
    guardrail_flags: list[str]


@app.post("/v1/run", response_model=RunResponse)
async def run_agent(body: RunRequest, _key: str | None = Depends(verify_api_key)) -> RunResponse:
    agent = get_agent()
    input_kwargs: dict[str, Any] = {
        "prompt": body.prompt,
        "history": body.history,
        "user_context": body.user_context,
        "user_id": body.user_id,
        "tenant_id": body.tenant_id,
    }
    if body.session_id:
        input_kwargs["session_id"] = body.session_id
    agent_input = AgentInput(**input_kwargs)

    try:
        result = await agent.run(agent_input)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    flags = [
        v.guardrail
        for report in (result.input_guardrails, result.output_guardrails)
        if report
        for v in report.verdicts
        if v.action != "allow"
    ]
    return RunResponse(
        text=result.text,
        outcome=result.outcome,
        confidence=result.confidence,
        request_id=agent_input.request_id,
        session_id=agent_input.session_id,
        usage={"input_tokens": result.usage.input_tokens, "output_tokens": result.usage.output_tokens},
        cost_usd=result.cost_usd,
        tool_calls=[t.tool for t in result.tool_executions],
        guardrail_flags=flags,
    )


class IngestRequest(BaseModel):
    documents: list[dict[str, Any]]  # [{id, text, metadata?}]


@app.post("/v1/ingest")
async def ingest(body: IngestRequest, _key: str | None = Depends(verify_api_key)) -> dict[str, int]:
    agent = get_agent()
    try:
        count = await agent.ingest(body.documents)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ingested": count}


@app.get("/v1/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.get("/v1/info")
async def info(_key: str | None = Depends(verify_api_key)) -> dict[str, Any]:
    agent = get_agent()
    return {
        "agent": agent.config.name,
        "agent_version": agent.config.version,
        "framework_version": __version__,
        "model": {"provider": agent.config.model.provider, "model": agent.config.model.model},
        "tools": list(agent.tools),
        "guardrails": {
            "input": [g.name for g in agent.input_guardrails],
            "output": [g.name for g in agent.output_guardrails],
        },
        "memory": {
            "vector_store": agent.config.memory.vector_store.provider
            if agent.config.memory.vector_store.enabled
            else None,
            "episodic": agent.config.memory.episodic.enabled,
            "knowledge_graph": agent.config.memory.knowledge_graph.enabled,
        },
    }
