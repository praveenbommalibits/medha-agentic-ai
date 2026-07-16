"""Audit logs & compliance.

Append-only JSONL record of every agent interaction: who asked what, which
guardrails fired, what was served, tokens and cost. One line per event —
trivially shippable to a SIEM / log pipeline. For regulated deployments,
point data_dir at write-once storage or forward the stream.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class AuditLogger:
    def __init__(self, data_dir: str | Path = ".agentic", enabled: bool = True) -> None:
        self.enabled = enabled
        self.path = Path(data_dir) / "audit.jsonl"
        self._lock = threading.Lock()

    def log(self, event_type: str, **fields: Any) -> None:
        if not self.enabled:
            return
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": event_type,
            **fields,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
