"""Generic named-component registry.

Every pluggable surface (LLM providers, vector stores, embedders, tools,
guardrails) is a Registry. Adding a backend = write a class + one register()
call; agent.yaml then selects it by name. No core code changes required.
"""

from __future__ import annotations

from typing import Callable, Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, Callable[..., T]] = {}

    def register(self, name: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
        def decorator(factory: Callable[..., T]) -> Callable[..., T]:
            if name in self._items:
                raise ValueError(f"{self.kind} '{name}' is already registered")
            self._items[name] = factory
            return factory

        return decorator

    def create(self, name: str, /, **kwargs) -> T:
        try:
            factory = self._items[name]
        except KeyError:
            available = ", ".join(sorted(self._items)) or "<none>"
            raise KeyError(f"Unknown {self.kind} '{name}'. Available: {available}") from None
        return factory(**kwargs)

    def names(self) -> list[str]:
        return sorted(self._items)
