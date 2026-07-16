"""Vector store (RAG) abstraction — semantic search over documents/chunks.

Two pluggable pieces:
  * Embedder     — text -> vector (hashing for offline/dev, OpenAI-compatible
                   for real deployments incl. local vLLM/Ollama embedding servers)
  * VectorStore  — persistence + similarity search (in-memory, Chroma, Qdrant, ...)
"""

from __future__ import annotations

import hashlib
import math
import os
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from agentic.registry import Registry


class Document(BaseModel):
    id: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchHit(BaseModel):
    document: Document
    score: float


class Embedder(ABC):
    dimensions: int

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        ...


embedder_registry: Registry[Embedder] = Registry("embedder")


@embedder_registry.register("hashing")
class HashingEmbedder(Embedder):
    """Deterministic, dependency-free embedder (token feature hashing).

    Good enough for tests, demos, and keyword-ish retrieval. Swap for a real
    embedding model in production via agent.yaml (embedder: openai_compatible).
    """

    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions

    async def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dimensions
            for token in text.lower().split():
                digest = hashlib.md5(token.encode()).digest()
                index = int.from_bytes(digest[:4], "little") % self.dimensions
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vec[index] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


@embedder_registry.register("openai_compatible")
class OpenAICompatibleEmbedder(Embedder):
    """Embeddings from any OpenAI-compatible endpoint (OpenAI, vLLM, Ollama...)."""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        dimensions: int = 1536,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        try:
            import openai
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "The 'openai' package is required for the openai_compatible embedder. "
                "Install with: pip install 'agentic-ai-prod[openai]'"
            ) from e
        self.model = model
        self.dimensions = dimensions
        self._client = openai.AsyncOpenAI(
            base_url=base_url or os.environ.get("OPENAI_BASE_URL") or None,
            api_key=api_key or os.environ.get("OPENAI_API_KEY") or "not-needed",
        )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        response = await self._client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in response.data]


class VectorStore(ABC):
    def __init__(self, collection: str, embedder: Embedder, **params: Any) -> None:
        self.collection = collection
        self.embedder = embedder
        self.params = params

    @abstractmethod
    async def add(self, documents: list[Document]) -> None:
        ...

    @abstractmethod
    async def search(self, query: str, top_k: int = 4, min_score: float = 0.0) -> list[SearchHit]:
        ...


vector_store_registry: Registry[VectorStore] = Registry("vector store")
