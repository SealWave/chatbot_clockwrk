from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.config import Settings
from content.chroma_store import (
    ChromaStoreError,
    ChromaVectorStore,
    VectorRecord,
)
from content.models import Chunk


class FakeCollection:
    def __init__(self) -> None:
        self.metadata: dict[str, str] | None = None
        self.rows: dict[str, tuple[str, dict[str, Any], list[float]]] = {}
        self.upsert_calls: list[dict[str, Any]] = []

    def count(self) -> int:
        return len(self.rows)

    def upsert(self, **kwargs: Any) -> None:
        self.upsert_calls.append(kwargs)
        for record_id, doc, metadata, embedding in zip(
            kwargs["ids"],
            kwargs["documents"],
            kwargs["metadatas"],
            kwargs["embeddings"],
            strict=True,
        ):
            self.rows[record_id] = (doc, metadata, embedding)

    def get(self, where: dict[str, str] | None = None, **_: Any) -> dict[str, Any]:
        selected = {
            key: row
            for key, row in self.rows.items()
            if where is None or row[1]["canonical_url"] == where["canonical_url"]
        }
        return {
            "ids": list(selected),
            "documents": [row[0] for row in selected.values()],
            "metadatas": [row[1] for row in selected.values()],
        }

    def query(self, **kwargs: Any) -> dict[str, Any]:
        selected = list(self.rows.items())[: kwargs["n_results"]]
        return {
            "ids": [[key for key, _ in selected]],
            "documents": [[row[0] for _, row in selected]],
            "metadatas": [[row[1] for _, row in selected]],
            "distances": [[0.25 for _ in selected]],
        }

    def delete(self, ids: list[str]) -> None:
        for record_id in ids:
            self.rows.pop(record_id, None)


class FakeClient:
    def __init__(self, collection: FakeCollection | None = None) -> None:
        self.collection = collection or FakeCollection()
        self.kwargs: dict[str, Any] = {}

    def get_or_create_collection(self, **kwargs: Any) -> FakeCollection:
        self.kwargs = kwargs
        return self.collection


def record(
    record_id: str = "chunk-1", canonical_url: str | None = None
) -> VectorRecord:
    url = canonical_url or "https://clockwrk.io/services"
    return VectorRecord(
        chunk=Chunk(record_id, "pricing answer", url, "Services", "Pricing", 0),
        content_hash="a" * 64,
        embedding=[1.0, 0.0],
        canonical_url=url,
    )


def test_collection_uses_external_cosine_embeddings_and_batches() -> None:
    client = FakeClient()
    settings = Settings(index_write_batch_size=1)
    store = ChromaVectorStore(settings, client=client)
    store.upsert([record(), record("chunk-2")])

    assert client.kwargs["metadata"] == {"hnsw:space": "cosine"}
    assert client.kwargs["embedding_function"] is None
    assert len(client.collection.upsert_calls) == 2
    assert client.collection.upsert_calls[0]["embeddings"] == [[1.0, 0.0]]
    assert store.count() == 2


def test_page_reads_query_metadata_and_delete() -> None:
    client = FakeClient()
    store = ChromaVectorStore(Settings(), client=client)
    store.upsert([record(), record("chunk-2", "https://clockwrk.io")])

    page = store.get_page("https://clockwrk.io/services")
    assert len(page) == 1
    assert page[0].chunk.text == "pricing answer"
    assert page[0].content_hash == "a" * 64
    assert page[0].canonical_url == "https://clockwrk.io/services"
    assert store.get_all_ids() == {"chunk-1", "chunk-2"}
    assert store.get_all() == store.get_all()
    assert store.query([1.0, 0.0], top_k=1)[0].distance == 0.25
    store.delete(["chunk-1"])
    assert store.get_all_ids() == {"chunk-2"}


def test_empty_upsert_and_delete_make_no_collection_calls() -> None:
    client = FakeClient()
    store = ChromaVectorStore(Settings(), client=client)
    store.upsert([])
    store.delete([])
    assert client.collection.upsert_calls == []


def test_malformed_chroma_result_is_reported_without_document_text() -> None:
    client = FakeClient()
    store = ChromaVectorStore(Settings(), client=client)
    client.collection.rows["bad"] = ("private contents", {}, [0.0])
    with pytest.raises(ChromaStoreError) as error:
        store.get_all()
    assert "private contents" not in str(error.value)


def test_store_safely_wraps_collection_failures_and_empty_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = FakeClient()
    store = ChromaVectorStore(Settings(), client=client)

    def fail(*_: Any, **__: Any) -> None:
        raise RuntimeError("private backend details")

    monkeypatch.setattr(client.collection, "count", fail)
    with pytest.raises(ChromaStoreError, match="count failed"):
        store.count()
    monkeypatch.setattr(client.collection, "count", lambda: 0)
    assert store.get_all() == []
    assert store.query([1.0], top_k=0) == []
    monkeypatch.setattr(client.collection, "upsert", fail)
    with pytest.raises(ChromaStoreError, match="upsert failed"):
        store.upsert([record()])
    monkeypatch.setattr(client.collection, "delete", fail)
    with pytest.raises(ChromaStoreError, match="delete failed"):
        store.delete(["chunk-1"])


def test_store_rejects_misaligned_columns_and_invalid_id_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = FakeClient()
    store = ChromaVectorStore(Settings(), client=client)
    monkeypatch.setattr(
        client.collection,
        "get",
        lambda **_: {"ids": ["a"], "documents": [], "metadatas": []},
    )
    with pytest.raises(ChromaStoreError, match="misaligned"):
        store.get_page("https://clockwrk.io")
    monkeypatch.setattr(client.collection, "get", lambda **_: {"ids": [1]})
    with pytest.raises(ChromaStoreError, match="invalid IDs"):
        store.get_all_ids()


def test_store_wraps_collection_creation_failure() -> None:
    class FailingClient:
        def get_or_create_collection(self, **_: Any) -> None:
            raise RuntimeError("private detail")

    with pytest.raises(ChromaStoreError, match="initialization failed"):
        ChromaVectorStore(Settings(), client=FailingClient())


def test_real_persistent_chroma_roundtrip(tmp_path: Path) -> None:
    chromadb = pytest.importorskip("chromadb")
    path = tmp_path / "chroma"
    settings = Settings(chroma_persist_directory=path)
    store = ChromaVectorStore(settings)
    store.upsert([record()])
    del store

    reopened = ChromaVectorStore(
        settings, client=chromadb.PersistentClient(path=str(path))
    )
    assert reopened.get_all_ids() == {"chunk-1"}
    assert reopened.get_page("https://clockwrk.io/services")[0].chunk.text == (
        "pricing answer"
    )
    match = reopened.query([1.0, 0.0], top_k=1)[0]
    assert match.chunk.source_url == "https://clockwrk.io/services"
    assert match.distance == pytest.approx(0.0)
    reopened.upsert([record()])
    assert reopened.count() == 1
    reopened.delete(["chunk-1"])
    assert reopened.count() == 0
