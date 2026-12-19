from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from threading import Event

import pytest

from content.chroma_retriever import ChromaRetriever, ChromaRetrieverError
from content.chroma_store import StoredChunk, VectorMatch
from content.embeddings import Embedder
from content.models import Chunk


class FakeStore:
    def __init__(self, rows: Sequence[StoredChunk] = ()) -> None:
        self.rows = list(rows)
        self.requested_k: list[int] = []

    def count(self) -> int:
        return len(self.rows)

    def get_page(self, canonical_url: str) -> Sequence[StoredChunk]:
        return [row for row in self.rows if row.canonical_url == canonical_url]

    def get_all_ids(self) -> set[str]:
        return {row.chunk.chunk_id for row in self.rows}

    def get_all(self) -> Sequence[StoredChunk]:
        return self.rows

    def upsert(self, records: Sequence[object]) -> None:
        del records

    def query(self, embedding: Sequence[float], *, top_k: int) -> Sequence[VectorMatch]:
        del embedding
        self.requested_k.append(top_k)
        return [VectorMatch(row.chunk, 0.4) for row in self.rows[:top_k]]

    def delete(self, ids: Sequence[str]) -> None:
        del ids


def row(distance_chunk: Chunk | None = None) -> StoredChunk:
    chunk = distance_chunk or Chunk(
        "id1",
        "Clockwrk provides design.",
        "https://clockwrk.io/services",
        "Services",
        "Design",
        0,
    )
    return StoredChunk(chunk, "a" * 64, "https://clockwrk.io/services")


def test_ready_empty_index_skips_embedding() -> None:
    store = FakeStore()
    embedder = Embedder(model_factory=lambda _: pytest.fail("model loaded"))
    retriever = ChromaRetriever(store, embedder)
    assert not retriever.ready
    assert asyncio.run(retriever.retrieve("question", top_k=5)) == []


def test_retrieval_bounds_k_converts_distance_and_preserves_provenance() -> None:
    store = FakeStore(
        [row(), row(Chunk("id2", "more", "https://clockwrk.io", "Home", "About", 1))]
    )
    embedder = Embedder(model_factory=lambda _: _VectorModel())
    retriever = ChromaRetriever(store, embedder)

    result = asyncio.run(retriever.retrieve("question", top_k=20))
    assert retriever.ready
    assert store.requested_k == [2]
    assert result[0].relevance == pytest.approx(0.6)
    assert result[0].chunk.source_url == "https://clockwrk.io/services"


class _VectorModel:
    def encode(self, sentences: Sequence[str], **_: object) -> list[list[float]]:
        return [[1.0, 0.0] for _ in sentences]

    def encode_query(self, sentences: Sequence[str], **_: object) -> list[list[float]]:
        return [[1.0, 0.0] for _ in sentences]

    def encode_document(
        self, sentences: Sequence[str], **_: object
    ) -> list[list[float]]:
        return [[1.0, 0.0] for _ in sentences]


@pytest.mark.parametrize(
    "distance,expected", [(0.0, 1.0), (0.4, 0.6), (1.2, 0.0), (2.0, 0.0)]
)
def test_cosine_distance_mapping(distance: float, expected: float) -> None:
    store = FakeStore([row()])
    store.query = lambda embedding, *, top_k: [VectorMatch(row().chunk, distance)]  # type: ignore[method-assign]
    retriever = ChromaRetriever(store, Embedder(model_factory=lambda _: _VectorModel()))
    assert asyncio.run(retriever.retrieve("question", top_k=1))[0].relevance == expected


def test_invalid_distance_rejected() -> None:
    store = FakeStore([row()])
    store.query = lambda embedding, *, top_k: [VectorMatch(row().chunk, 2.01)]  # type: ignore[method-assign]
    retriever = ChromaRetriever(store, Embedder(model_factory=lambda _: _VectorModel()))
    with pytest.raises(ChromaRetrieverError, match="invalid score"):
        asyncio.run(retriever.retrieve("question", top_k=1))


def test_blocking_embedding_and_query_do_not_block_event_loop() -> None:
    entered = Event()
    release = Event()

    class BlockingModel(_VectorModel):
        def encode_query(
            self, sentences: Sequence[str], **kwargs: object
        ) -> list[list[float]]:
            entered.set()
            release.wait(timeout=2)
            return super().encode_query(sentences, **kwargs)

    async def exercise() -> None:
        retriever = ChromaRetriever(
            FakeStore([row()]), Embedder(model_factory=lambda _: BlockingModel())
        )
        task = asyncio.create_task(retriever.retrieve("question", top_k=1))
        for _ in range(100):
            if entered.is_set():
                break
            await asyncio.sleep(0.005)
        before = time.monotonic()
        await asyncio.sleep(0.01)
        assert time.monotonic() - before >= 0.009
        assert not task.done()
        release.set()
        assert await task

    asyncio.run(exercise())
