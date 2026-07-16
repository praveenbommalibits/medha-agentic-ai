"""In-process vector store — zero dependencies. Dev, tests, and small corpora."""

from __future__ import annotations

from agentic.memory.vector.base import (
    Document,
    Embedder,
    SearchHit,
    VectorStore,
    vector_store_registry,
)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


@vector_store_registry.register("in_memory")
class InMemoryVectorStore(VectorStore):
    def __init__(self, collection: str, embedder: Embedder, **params) -> None:
        super().__init__(collection, embedder, **params)
        self._docs: list[Document] = []
        self._vectors: list[list[float]] = []

    async def add(self, documents: list[Document]) -> None:
        vectors = await self.embedder.embed([d.text for d in documents])
        self._docs.extend(documents)
        self._vectors.extend(vectors)

    async def search(self, query: str, top_k: int = 4, min_score: float = 0.0) -> list[SearchHit]:
        if not self._docs:
            return []
        [query_vec] = await self.embedder.embed([query])
        scored = [
            SearchHit(document=doc, score=_cosine(query_vec, vec))
            for doc, vec in zip(self._docs, self._vectors)
        ]
        scored.sort(key=lambda h: h.score, reverse=True)
        return [h for h in scored[:top_k] if h.score >= min_score]
