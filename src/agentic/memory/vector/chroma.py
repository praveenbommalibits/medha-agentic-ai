"""ChromaDB vector store — local persistent RAG (single-node, file-backed)."""

from __future__ import annotations

import os

from agentic.memory.vector.base import (
    Document,
    Embedder,
    SearchHit,
    VectorStore,
    vector_store_registry,
)


@vector_store_registry.register("chroma")
class ChromaVectorStore(VectorStore):
    def __init__(self, collection: str, embedder: Embedder, path: str | None = None, **params) -> None:
        super().__init__(collection, embedder, **params)
        try:
            import chromadb
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "The 'chromadb' package is required for the chroma vector store. "
                "Install with: pip install 'agentic-ai-prod[chroma]'"
            ) from e
        self._client = chromadb.PersistentClient(
            path=path or os.environ.get("CHROMA_PATH") or ".agentic/chroma"
        )
        self._collection = self._client.get_or_create_collection(collection)

    async def add(self, documents: list[Document]) -> None:
        vectors = await self.embedder.embed([d.text for d in documents])
        self._collection.upsert(
            ids=[d.id for d in documents],
            embeddings=vectors,
            documents=[d.text for d in documents],
            metadatas=[d.metadata or None for d in documents],
        )

    async def search(self, query: str, top_k: int = 4, min_score: float = 0.0) -> list[SearchHit]:
        [query_vec] = await self.embedder.embed([query])
        result = self._collection.query(query_embeddings=[query_vec], n_results=top_k)
        hits: list[SearchHit] = []
        for i, doc_id in enumerate(result["ids"][0]):
            score = 1.0 - result["distances"][0][i]  # cosine distance -> similarity
            if score < min_score:
                continue
            hits.append(
                SearchHit(
                    document=Document(
                        id=doc_id,
                        text=result["documents"][0][i],
                        metadata=(result["metadatas"][0][i] or {}),
                    ),
                    score=score,
                )
            )
        return hits
