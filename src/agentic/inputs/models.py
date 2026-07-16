"""Layer 1 — Inputs.

Everything entering the agent is normalized into one envelope:
user prompt, chat history, user/system context, files, and upstream system
data. The orchestration engine only ever sees an AgentInput, so any channel
(HTTP, queue, CLI, another agent) can feed the same agent.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class Attachment(BaseModel):
    """File/document reference. `content` carries extracted text when the
    caller has already parsed the file; `uri` points at object storage
    otherwise (parsing is intentionally left to the ingestion pipeline)."""

    name: str
    media_type: str = "text/plain"
    content: str | None = None
    uri: str | None = None


class AgentInput(BaseModel):
    prompt: str
    history: list[ChatTurn] = Field(default_factory=list)
    attachments: list[Attachment] = Field(default_factory=list)
    # Caller-supplied context (user profile, locale, upstream system data...)
    user_context: dict[str, Any] = Field(default_factory=dict)
    session_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    request_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    tenant_id: str | None = None
    user_id: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
