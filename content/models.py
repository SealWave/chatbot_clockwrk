"""Immutable records shared by the scraper, indexer, and retrieval service."""

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True, slots=True)
class PageSection:
    """A meaningful text section and the public URL used to cite it."""

    heading: str
    text: str
    source_url: str


@dataclass(frozen=True, slots=True)
class PageDocument:
    """Normalized content extracted from one approved public page."""

    title: str
    original_url: str
    canonical_url: str
    fetched_at: datetime
    content_hash: str
    sections: tuple[PageSection, ...]


@dataclass(frozen=True, slots=True)
class Chunk:
    """A searchable passage with enough provenance to create a citation."""

    chunk_id: str
    text: str
    source_url: str
    page_title: str
    section_heading: str
    chunk_index: int
