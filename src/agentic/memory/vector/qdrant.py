"""Qdrant vector store — production-grade, self-hostable (fits air-gapped/VPC)."""

from __future__ import annotations

import os
import uuid

from agentic.memory.vector.base import (
    Document,
    Embedder,
    SearchHit,
    VectorStore,
    vector_store_registry,
)


@vector_store_registry.register("qdrant")
class QdrantVectorStore(VectorStore):
    def __init__(self, collection: str, embedder: Embedder, url: str | None = None, **params) -> None:
        super().__init__(collection, embedder, **params)
        try:
            from qdrant_client import AsyncQdrantClient
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "The 'qdrant-client' package is required for the qdrant vector store. "
                "Install with: pip install 'agentic-ai-prod[qdrant]'"
            ) from e
        self._client = AsyncQdrantClient(url=url or os.environ.get("QDRANT_URL") or "http://localhost:6333")
        self._ready = False

    async def _ensure_collection(self) -> None:
        if self._ready:
            return
        from qdrant_client import models

        if not await self._client.collection_exists(self.collection):
            await self._client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(
                    size=self.embedder.dimensions, distance=models.Distance.COSINE
                ),
            )
        self._ready = True

    async def add(self, documents: list[Document]) -> None:
        from qdrant_client import models

        await self._ensure_collection()
        vectors = await self.embedder.embed([d.text for d in documents])
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, d.id)),
                vector=vec,
                payload={"doc_id": d.id, "text": d.text, **d.metadata},
            )
            for d, vec in zip(documents, vectors)
        ]
        await self._client.upsert(collection_name=self.collection, points=points)

    async def search(self, query: str, top_k: int = 4, min_score: float = 0.0) -> list[SearchHit]:
        await self._ensure_collection()
        [query_vec] = await self.embedder.embed([query])
        result = await self._client.query_points(
            collection_name=self.collection, query=query_vec, limit=top_k, score_threshold=min_score or None
        )
        hits: list[SearchHit] = []
        for point in result.points:
            payload = dict(point.payload or {})
            text = payload.pop("text", "")
            doc_id = payload.pop("doc_id", str(point.id))
            hits.append(SearchHit(document=Document(id=doc_id, text=text, metadata=payload), score=point.score))
        return hits
