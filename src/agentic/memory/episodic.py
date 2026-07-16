"""Episodic (long-term) memory — past interactions, outcomes, decisions.

SQLite-backed so it works everywhere with zero infrastructure, including
air-gapped hosts. Each completed run is stored as an episode; recent episodes
for the same session/user are recalled into new runs so the agent learns and
stays consistent across conversations. Swap for Postgres by reimplementing
this class against your database.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel


class Episode(BaseModel):
    session_id: str
    user_id: str | None = None
    tenant_id: str | None = None
    prompt: str
    response: str
    outcome: str = "completed"  # completed | blocked | error
    metadata: dict[str, Any] = {}
    created_at: str = ""


class EpisodicMemory:
    def __init__(self, db_path: str | Path = ".agentic/episodic.db") -> None:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                user_id TEXT,
                tenant_id TEXT,
                prompt TEXT NOT NULL,
                response TEXT NOT NULL,
                outcome TEXT NOT NULL,
                metadata TEXT NOT NULL,
                created_at TEXT NOT NULL
            )"""
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_episodes_session ON episodes(session_id, id)"
        )
        self._conn.commit()

    def store(self, episode: Episode) -> None:
        episode.created_at = episode.created_at or datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                "INSERT INTO episodes (session_id, user_id, tenant_id, prompt, response, outcome, "
                "metadata, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    episode.session_id,
                    episode.user_id,
                    episode.tenant_id,
                    episode.prompt,
                    episode.response,
                    episode.outcome,
                    json.dumps(episode.metadata, default=str),
                    episode.created_at,
                ),
            )
            self._conn.commit()

    def recall(self, session_id: str, user_id: str | None = None, limit: int = 3) -> list[Episode]:
        """Most recent episodes for this session (fallback: this user)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT session_id, user_id, tenant_id, prompt, response, outcome, metadata, created_at "
                "FROM episodes WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
            if not rows and user_id:
                rows = self._conn.execute(
                    "SELECT session_id, user_id, tenant_id, prompt, response, outcome, metadata, created_at "
                    "FROM episodes WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                    (user_id, limit),
                ).fetchall()
        return [
            Episode(
                session_id=r[0], user_id=r[1], tenant_id=r[2], prompt=r[3], response=r[4],
                outcome=r[5], metadata=json.loads(r[6]), created_at=r[7],
            )
            for r in reversed(rows)
        ]
