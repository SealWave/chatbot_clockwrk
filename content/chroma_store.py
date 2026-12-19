"""Persistent Chroma adapter with externally generated embeddings."""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, cast

from app.config import Settings
from content.models import Chunk


class ChromaStoreError(RuntimeError):
    """Safe error raised when Chroma returns malformed or failed operations."""


@dataclass(frozen=True, slots=True)
class StoredChunk:
    """A chunk and the content hash of its source page."""

    chunk: Chunk
    content_hash: str
    canonical_url: str


@dataclass(frozen=True, slots=True)
class VectorMatch:
    """A stored chunk with Chroma's cosine distance."""

    chunk: Chunk
    distance: float


@dataclass(frozen=True, slots=True)
class VectorRecord:
    """A chunk, source page digest, and externally computed vector."""

    chunk: Chunk
    content_hash: str
    embedding: Sequence[float]
    canonical_url: str


class VectorStore(Protocol):
    """Storage operations required by ingestion and retrieval."""

    def count(self) -> int: ...

    def get_page(self, canonical_url: str) -> Sequence[StoredChunk]: ...

    def get_all_ids(self) -> set[str]: ...

    def get_all(self) -> Sequence[StoredChunk]: ...

    def upsert(self, records: Sequence[VectorRecord]) -> None: ...

    def query(
        self, embedding: Sequence[float], *, top_k: int
    ) -> Sequence[VectorMatch]: ...

    def delete(self, ids: Sequence[str]) -> None: ...


class ChromaVectorStore:
    """Map the app's vector contracts to a persistent cosine Chroma collection."""

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self._settings = settings
        if client is None:
            try:
                chromadb = importlib.import_module("chromadb")
            except ImportError as exc:
                raise RuntimeError(
                    "Install the indexing extra to use the local Chroma index."
                ) from exc
            settings.chroma_persist_directory.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(
                path=str(settings.chroma_persist_directory)
            )
        self._client = client
        try:
            self._collection = client.get_or_create_collection(
                name=settings.chroma_collection_name,
                metadata={"hnsw:space": "cosine"},
                embedding_function=None,
            )
        except Exception as exc:
            raise ChromaStoreError("Chroma collection initialization failed.") from exc

    def count(self) -> int:
        """Return the number of indexed chunks."""
        try:
            return int(self._collection.count())
        except Exception as exc:
            raise ChromaStoreError("Chroma count failed.") from exc

    def get_page(self, canonical_url: str) -> list[StoredChunk]:
        """Read all records owned by one canonical page URL."""
        try:
            result = self._collection.get(
                where={"canonical_url": canonical_url},
                include=["documents", "metadatas"],
            )
            return self._stored_rows(result, "get page")
        except ChromaStoreError:
            raise
        except Exception as exc:
            raise ChromaStoreError("Chroma page read failed.") from exc

    def get_all(self) -> list[StoredChunk]:
        """Read all records for deterministic snapshot reconciliation."""
        if self.count() == 0:
            return []
        try:
            result = self._collection.get(include=["documents", "metadatas"])
            return self._stored_rows(result, "get all")
        except ChromaStoreError:
            raise
        except Exception as exc:
            raise ChromaStoreError("Chroma index read failed.") from exc

    def get_all_ids(self) -> set[str]:
        """Return IDs of all stored chunks."""
        try:
            result = self._collection.get(include=[])
            ids = result.get("ids")
            if not isinstance(ids, list) or any(
                not isinstance(item, str) for item in ids
            ):
                raise ChromaStoreError("Chroma returned invalid IDs.")
            return set(ids)
        except ChromaStoreError:
            raise
        except Exception as exc:
            raise ChromaStoreError("Chroma ID read failed.") from exc

    def upsert(self, records: Sequence[VectorRecord]) -> None:
        """Insert or replace records in configured bounded write batches."""
        for start in range(0, len(records), self._settings.index_write_batch_size):
            batch = records[start : start + self._settings.index_write_batch_size]
            try:
                self._collection.upsert(
                    ids=[record.chunk.chunk_id for record in batch],
                    documents=[record.chunk.text for record in batch],
                    metadatas=[self._metadata(record) for record in batch],
                    embeddings=[list(record.embedding) for record in batch],
                )
            except Exception as exc:
                raise ChromaStoreError("Chroma upsert failed.") from exc

    def query(self, embedding: Sequence[float], *, top_k: int) -> list[VectorMatch]:
        """Return nearest records, retaining Chroma distance ordering."""
        if top_k <= 0:
            return []
        try:
            result = self._collection.query(
                query_embeddings=[list(embedding)],
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )
            ids = _nested_column(result, "ids")
            documents = _nested_column(result, "documents")
            metadatas = _nested_column(result, "metadatas")
            distances = _nested_column(result, "distances")
            if not (len(ids) == len(documents) == len(metadatas) == len(distances)):
                raise ChromaStoreError("Chroma query returned misaligned results.")
            matches: list[VectorMatch] = []
            for record_id, text, metadata, distance in zip(
                ids, documents, metadatas, distances, strict=True
            ):
                chunk, _ = _make_chunk(record_id, text, metadata)
                matches.append(VectorMatch(chunk=chunk, distance=float(distance)))
            return matches
        except ChromaStoreError:
            raise
        except Exception as exc:
            raise ChromaStoreError("Chroma query failed.") from exc

    def delete(self, ids: Sequence[str]) -> None:
        """Delete selected IDs without making empty calls to Chroma."""
        if not ids:
            return
        try:
            self._collection.delete(ids=list(ids))
        except Exception as exc:
            raise ChromaStoreError("Chroma delete failed.") from exc

    @staticmethod
    def _metadata(record: VectorRecord) -> dict[str, str | int]:
        return {
            "canonical_url": record.canonical_url,
            "source_url": record.chunk.source_url,
            "page_title": record.chunk.page_title,
            "section_heading": record.chunk.section_heading,
            "chunk_index": record.chunk.chunk_index,
            "content_hash": record.content_hash,
        }

    @staticmethod
    def _stored_rows(result: dict[str, Any], operation: str) -> list[StoredChunk]:
        ids = result.get("ids")
        documents = result.get("documents")
        metadatas = result.get("metadatas")
        if (
            not isinstance(ids, list)
            or not isinstance(documents, list)
            or not isinstance(metadatas, list)
        ):
            raise ChromaStoreError(f"Chroma {operation} returned incomplete columns.")
        if not (len(ids) == len(documents) == len(metadatas)):
            raise ChromaStoreError(f"Chroma {operation} returned misaligned columns.")
        rows: list[StoredChunk] = []
        for record_id, text, metadata in zip(ids, documents, metadatas, strict=True):
            chunk, values = _make_chunk(record_id, text, metadata)
            rows.append(
                StoredChunk(
                    chunk=chunk,
                    content_hash=cast(str, values["content_hash"]),
                    canonical_url=cast(str, values["canonical_url"]),
                )
            )
        return rows


def _nested_column(result: dict[str, Any], name: str) -> list[Any]:
    column = result.get(name)
    if (
        not isinstance(column, list)
        or len(column) != 1
        or not isinstance(column[0], list)
    ):
        raise ChromaStoreError(f"Chroma query returned invalid {name}.")
    return column[0]


def _make_chunk(
    record_id: Any, text: Any, metadata: Any
) -> tuple[Chunk, dict[str, str | int]]:
    required = {
        "canonical_url": str,
        "source_url": str,
        "page_title": str,
        "section_heading": str,
        "chunk_index": int,
        "content_hash": str,
    }
    if (
        not isinstance(record_id, str)
        or not isinstance(text, str)
        or not isinstance(metadata, dict)
    ):
        raise ChromaStoreError("Chroma returned an invalid record.")
    values: dict[str, str | int] = {}
    for key, expected_type in required.items():
        value = metadata.get(key)
        if not isinstance(value, expected_type):
            raise ChromaStoreError(f"Chroma record {record_id} has invalid {key}.")
        values[key] = cast(str | int, value)
    chunk = Chunk(
        chunk_id=record_id,
        text=text,
        source_url=cast(str, values["source_url"]),
        page_title=cast(str, values["page_title"]),
        section_heading=cast(str, values["section_heading"]),
        chunk_index=cast(int, values["chunk_index"]),
    )
    return chunk, values
