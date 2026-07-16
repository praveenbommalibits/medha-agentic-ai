"""Working memory (short-term) — the current session's message window.

Holds the live conversation plus intermediate steps (tool calls/results) with
a sliding-window cap so long loops don't blow the context budget. Anything
that must outlive the session belongs in episodic or vector memory.
"""

from __future__ import annotations

from typing import Any

from agentic.llm.base import Message


class WorkingMemory:
    def __init__(self, max_messages: int = 40) -> None:
        self.max_messages = max_messages
        self._messages: list[Message] = []
        self.context_vars: dict[str, Any] = {}  # scratch space for the current run

    def add(self, message: Message) -> None:
        self._messages.append(message)

    def extend(self, messages: list[Message]) -> None:
        self._messages.extend(messages)

    @property
    def messages(self) -> list[Message]:
        """Window trimmed from the front, never splitting an assistant
        tool-call turn from its tool results (providers reject orphans)."""
        window = self._messages[-self.max_messages:]
        while window and window[0].role == "tool":
            window = window[1:]
        return window

    def clear(self) -> None:
        self._messages.clear()
        self.context_vars.clear()
