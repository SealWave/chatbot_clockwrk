"""Safe full-snapshot and partial-snapshot indexing for scraped documents."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from app.config import Settings
from app.source_urls import is_trusted_source_url
from content.chroma_store import (
    ChromaVectorStore,
    StoredChunk,
    VectorRecord,
    VectorStore,
)
from content.chunking import chunk_document
from content.embeddings import Embedder
from content.models import Chunk, PageDocument
from content.scraper_schema import read_scraped_jsonl


class DocumentEmbedder(Protocol):
    """Passage-embedding interface required for index preparation."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...


@dataclass(frozen=True, slots=True)
class IndexReport:
    """Counts returned after one successfully prepared and applied snapshot."""

    pages_seen: int
    pages_unchanged: int
    chunks_upserted: int
    chunks_removed: int


class IndexService:
    """Validate a complete snapshot before writing vectors or deleting stale IDs."""

    def __init__(
        self, store: VectorStore, embedder: DocumentEmbedder, settings: Settings
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._settings = settings

    def index_snapshot(
        self,
        documents: Sequence[PageDocument],
        *,
        upsert_only: bool = False,
        rebuild: bool = False,
    ) -> IndexReport:
        """Prepare changed pages, write all vectors, then reconcile stale IDs."""
        document_map = _validate_documents(documents)
        current_rows = list(self._store.get_all())
        current_by_page: dict[str, list[StoredChunk]] = {}
        for row in current_rows:
            current_by_page.setdefault(row.canonical_url, []).append(row)

        prepared_chunks: list[tuple[PageDocument, list[Chunk]]] = []
        unchanged = 0
        for canonical_url, document in document_map.items():
            rows = current_by_page.get(canonical_url, [])
            hashes = {row.content_hash for row in rows}
            if not rebuild and rows and hashes == {document.content_hash}:
                unchanged += 1
                continue
            chunks = chunk_document(
                document,
                target_tokens=self._settings.chunk_target_tokens,
                overlap_tokens=self._settings.chunk_overlap_tokens,
                model_name=self._settings.embedding_model,
            )
            prepared_chunks.append((document, chunks))

        flat_chunks = [chunk for _, chunks in prepared_chunks for chunk in chunks]
        vectors = (
            self._embedder.embed_documents([chunk.text for chunk in flat_chunks])
            if flat_chunks
            else []
        )
        if len(vectors) != len(flat_chunks):
            raise ValueError(
                "The embedding model returned a different number of vectors."
            )

        records: list[VectorRecord] = []
        vector_index = 0
        for document, chunks in prepared_chunks:
            for chunk in chunks:
                records.append(
                    VectorRecord(
                        chunk=chunk,
                        content_hash=document.content_hash,
                        embedding=vectors[vector_index],
                        canonical_url=document.canonical_url,
                    )
                )
                vector_index += 1

        new_ids_by_page = {
            document.canonical_url: {chunk.chunk_id for chunk in chunks}
            for document, chunks in prepared_chunks
        }
        ids_to_remove: set[str] = set()
        for row in current_rows:
            canonical_url = row.canonical_url
            if canonical_url not in document_map:
                if not upsert_only:
                    ids_to_remove.add(row.chunk.chunk_id)
            elif canonical_url in new_ids_by_page:
                if row.chunk.chunk_id not in new_ids_by_page[canonical_url]:
                    ids_to_remove.add(row.chunk.chunk_id)

        self._store.upsert(records)
        self._store.delete(sorted(ids_to_remove))
        return IndexReport(
            pages_seen=len(documents),
            pages_unchanged=unchanged,
            chunks_upserted=len(records),
            chunks_removed=len(ids_to_remove),
        )


def _validate_documents(documents: Sequence[PageDocument]) -> dict[str, PageDocument]:
    """Reject malformed provenance and duplicate page identities before IO writes."""
    by_url: dict[str, PageDocument] = {}
    for document in documents:
        if document.canonical_url in by_url:
            raise ValueError("Snapshot contains duplicate canonical URLs.")
        if not is_trusted_source_url(
            document.canonical_url
        ) or not is_trusted_source_url(document.original_url):
            raise ValueError("Snapshot contains an untrusted page URL.")
        if not document.sections or any(
            not section.text.strip() or not is_trusted_source_url(section.source_url)
            for section in document.sections
        ):
            raise ValueError("Snapshot contains an invalid page section.")
        by_url[document.canonical_url] = document
    return by_url


def main() -> None:
    """Run the indexing CLI against one Scrapy-produced JSONL snapshot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--upsert-only", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    settings = Settings()
    store = ChromaVectorStore(settings)
    embedder = Embedder()
    report = IndexService(store, embedder, settings).index_snapshot(
        read_scraped_jsonl(args.input),
        upsert_only=args.upsert_only,
        rebuild=args.rebuild,
    )
    print(
        f"Indexed {report.pages_seen} pages: {report.pages_unchanged} unchanged, "
        f"{report.chunks_upserted} chunks written, "
        f"{report.chunks_removed} chunks removed."
    )


if __name__ == "__main__":
    main()
