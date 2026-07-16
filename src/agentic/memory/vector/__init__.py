from agentic.memory.vector.base import (
    Document,
    Embedder,
    SearchHit,
    VectorStore,
    embedder_registry,
    vector_store_registry,
)

# Self-registering backends (optional deps fail only on instantiation)
from agentic.memory.vector import chroma as _chroma  # noqa: F401
from agentic.memory.vector import in_memory as _in_memory  # noqa: F401
from agentic.memory.vector import qdrant as _qdrant  # noqa: F401

__all__ = [
    "Document",
    "Embedder",
    "SearchHit",
    "VectorStore",
    "embedder_registry",
    "vector_store_registry",
]
