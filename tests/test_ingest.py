from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

import pytest

from app.config import Settings
from content.chroma_store import StoredChunk, VectorMatch, VectorRecord
from content.ingest import IndexService
from content.models import Chunk, PageDocument, PageSection


class FakeStore:
    def __init__(self) -> None:
        self.rows: dict[str, StoredChunk] = {}
        self.upsert_calls: list[list[VectorRecord]] = []
        self.delete_calls: list[list[str]] = []

    def count(self) -> int:
        return len(self.rows)

    def get_page(self, canonical_url: str) -> Sequence[StoredChunk]:
        return [row for row in self.rows.values() if row.canonical_url == canonical_url]

    def get_all_ids(self) -> set[str]:
        return set(self.rows)

    def get_all(self) -> Sequence[StoredChunk]:
        return list(self.rows.values())

    def upsert(self, records: Sequence[VectorRecord]) -> None:
        batch = list(records)
        self.upsert_calls.append(batch)
        self.rows.update(
            {
                record.chunk.chunk_id: StoredChunk(
                    record.chunk, record.content_hash, record.canonical_url
                )
                for record in batch
            }
        )

    def query(self, embedding: Sequence[float], *, top_k: int) -> Sequence[VectorMatch]:
        del embedding, top_k
        return []

    def delete(self, ids: Sequence[str]) -> None:
        self.delete_calls.append(list(ids))
        for record_id in ids:
            self.rows.pop(record_id, None)


class FakeEmbedder:
    def __init__(self) -> None:
        self.batches: list[list[str]] = []
        self.fail = False

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.batches.append(list(texts))
        if self.fail:
            raise RuntimeError("embedding unavailable")
        return [[1.0, 0.0] for _ in texts]


def doc(
    *,
    title: str = "Services",
    url: str = "https://clockwrk.io/services",
    digest: str = "a" * 64,
) -> PageDocument:
    return PageDocument(
        title=title,
        original_url=url,
        canonical_url=url,
        fetched_at=datetime(2026, 12, 19, tzinfo=UTC),
        content_hash=digest,
        sections=(PageSection("Overview", f"Clockwrk offers {title}.", url),),
    )


def fake_chunker(document: PageDocument, **_: object) -> list[Chunk]:
    text = document.sections[0].text
    return [
        Chunk(
            chunk_id=f"{document.canonical_url}-{document.content_hash[:4]}",
            text=text,
            source_url=document.sections[0].source_url,
            page_title=document.title,
            section_heading="Overview",
            chunk_index=0,
        )
    ]


def service(
    monkeypatch: pytest.MonkeyPatch,
    store: FakeStore,
    embedder: FakeEmbedder | None = None,
) -> tuple[IndexService, FakeEmbedder]:
    monkeypatch.setattr("content.ingest.chunk_document", fake_chunker)
    active_embedder = embedder or FakeEmbedder()
    return IndexService(store, active_embedder, Settings()), active_embedder


def test_first_index_and_identical_rerun_skip_embedding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = FakeStore()
    indexer, embedder = service(monkeypatch, store)
    first = indexer.index_snapshot([doc()])
    second = indexer.index_snapshot([doc()])
    assert first.chunks_upserted == 1
    assert second.pages_unchanged == 1
    assert second.chunks_upserted == 0
    assert len(embedder.batches) == 1


def test_changed_page_replaces_old_chunk_and_rebuild_forces_embedding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = FakeStore()
    indexer, embedder = service(monkeypatch, store)
    indexer.index_snapshot([doc()])
    report = indexer.index_snapshot([doc(title="New", digest="b" * 64)])
    assert report.chunks_upserted == 1
    assert report.chunks_removed == 1
    rebuild = indexer.index_snapshot([doc(title="New", digest="b" * 64)], rebuild=True)
    assert rebuild.chunks_upserted == 1
    assert len(embedder.batches) == 3


def test_full_snapshot_deletes_missing_pages_but_upsert_only_keeps_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = FakeStore()
    indexer, _ = service(monkeypatch, store)
    indexer.index_snapshot([doc(), doc(url="https://clockwrk.io")])
    partial = indexer.index_snapshot([doc()], upsert_only=True)
    assert partial.chunks_removed == 0
    assert len(store.rows) == 2
    full = indexer.index_snapshot([doc()])
    assert full.chunks_removed == 1
    assert len(store.rows) == 1
    empty = indexer.index_snapshot([])
    assert empty.chunks_removed == 1
    assert store.rows == {}


def test_duplicate_page_validation_and_embedding_failure_write_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = FakeStore()
    indexer, embedder = service(monkeypatch, store)
    with pytest.raises(ValueError, match="duplicate"):
        indexer.index_snapshot([doc(), doc()])
    assert not store.upsert_calls
    embedder.fail = True
    with pytest.raises(RuntimeError, match="embedding"):
        indexer.index_snapshot([doc()])
    assert not store.upsert_calls
    assert not store.delete_calls


def test_upsert_only_can_add_pages_without_removing_absent_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = FakeStore()
    indexer, _ = service(monkeypatch, store)
    indexer.index_snapshot([doc()])
    report = indexer.index_snapshot([doc(url="https://clockwrk.io")], upsert_only=True)
    assert report.chunks_upserted == 1
    assert len(store.rows) == 2
