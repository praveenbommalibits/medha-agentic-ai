"""Multi-tenant architecture support.

A contextvar-based tenant context that flows through async calls without
plumbing a parameter everywhere. When platform.multi_tenant is enabled the
engine requires a tenant_id on every request; memory collections and audit
records are namespaced by it.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

_current_tenant: ContextVar[str | None] = ContextVar("agentic_tenant", default=None)


def current_tenant() -> str | None:
    return _current_tenant.get()


@contextmanager
def tenant_scope(tenant_id: str | None) -> Iterator[None]:
    token = _current_tenant.set(tenant_id)
    try:
        yield
    finally:
        _current_tenant.reset(token)


def namespaced(name: str, tenant_id: str | None = None) -> str:
    """Namespace a collection/resource name by tenant (e.g. vector collections)."""
    tenant = tenant_id or current_tenant()
    return f"{tenant}__{name}" if tenant else name
