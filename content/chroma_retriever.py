"""Async Retriever adapter for the local Chroma vector store."""

from __future__ import annotations

import asyncio
import math

from content.chroma_store import ChromaStoreError, VectorStore
from content.embeddings import Embedder
from content.retrieval import RetrievedChunk


class ChromaRetrieverError(RuntimeError):
    """Safe failure raised when local vector retrieval is unavailable."""


class ChromaRetriever:
    """Implement async retrieval while offloading blocking local model/DB work."""

    def __init__(self, store: VectorStore, embedder: Embedder) -> None:
        self._store = store
        self._embedder = embedder

    @property
    def ready(self) -> bool:
        """Return whether the collection currently contains searchable vectors."""
        try:
            return self._store.count() > 0
        except ChromaStoreError:
            return False

    async def retrieve(self, question: str, *, top_k: int) -> list[RetrievedChunk]:
        """Embed one question and return its highest-ranked valid matches."""
        try:
            count = await asyncio.to_thread(self._store.count)
            if count <= 0:
                return []
            vector = await asyncio.to_thread(self._embedder.embed_query, question)
            matches = await asyncio.to_thread(
                self._store.query,
                vector,
                top_k=max(1, min(top_k, count)),
            )
        except Exception as exc:
            raise ChromaRetrieverError(
                "The local Clockwrk index could not be queried."
            ) from exc

        results: list[RetrievedChunk] = []
        for match in matches:
            distance = match.distance
            if not math.isfinite(distance) or not 0.0 <= distance <= 2.0:
                raise ChromaRetrieverError("The local index returned an invalid score.")
            score = max(0.0, min(1.0, 1.0 - distance))
            results.append(RetrievedChunk(chunk=match.chunk, relevance=score))
        return results
