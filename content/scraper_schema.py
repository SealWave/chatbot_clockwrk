"""Validated JSONL boundary for documents emitted by the Clockwrk scraper."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError

from app.source_urls import is_trusted_source_url
from content.models import PageDocument, PageSection


class ScrapedDataError(ValueError):
    """A safe error identifying a malformed scraper file and line."""


class ScrapedSection(BaseModel):
    """A scraped heading and its source-attributed text."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    heading: str
    text: str = Field(min_length=1)
    source_url: str


class ScrapedPage(BaseModel):
    """Versioned page record written as one line of scraper JSONL."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1]
    title: str = Field(min_length=1)
    original_url: str
    canonical_url: str
    fetched_at: AwareDatetime
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    sections: list[ScrapedSection] = Field(min_length=1)


def normalize_text(value: str) -> str:
    """Normalize Unicode and horizontal whitespace, retaining paragraphs."""
    normalized = unicodedata.normalize("NFC", value.replace("\r\n", "\n"))
    paragraphs = re.split(r"\n[ \t]*\n+", normalized)
    cleaned = [
        "\n".join(
            re.sub(r"[\t\f\v ]+", " ", line).strip() for line in paragraph.split("\n")
        ).strip()
        for paragraph in paragraphs
        if paragraph.strip()
    ]
    return "\n\n".join(paragraph for paragraph in cleaned if paragraph)


def canonical_page_hash(
    title: str, canonical_url: str, sections: Sequence[ScrapedSection]
) -> str:
    """Hash normalized page values using the versioned JSON canonical form."""
    payload = {
        "canonical_url": normalize_text(canonical_url),
        "title": normalize_text(title),
        "sections": [
            {
                "heading": normalize_text(section.heading),
                "text": normalize_text(section.text),
                "source_url": section.source_url,
            }
            for section in sections
        ],
    }
    serialized = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def normalize_page(page: ScrapedPage) -> PageDocument:
    """Validate source provenance and convert a page to shared app records."""
    title = normalize_text(page.title)
    canonical_url = page.canonical_url.strip()
    if not title:
        raise ValueError("Page title must not be blank.")
    for url in (
        page.original_url,
        canonical_url,
        *(section.source_url for section in page.sections),
    ):
        if not is_trusted_source_url(url):
            raise ValueError("Page contains an untrusted Clockwrk source URL.")

    sections = tuple(
        PageSection(
            heading=normalize_text(section.heading),
            text=normalize_text(section.text),
            source_url=section.source_url,
        )
        for section in page.sections
    )
    hash_sections = tuple(
        ScrapedSection(
            heading=section.heading,
            text=section.text,
            source_url=section.source_url,
        )
        for section in sections
    )
    expected = canonical_page_hash(title, canonical_url, hash_sections)
    if page.content_hash != expected:
        raise ValueError("Page content hash does not match normalized content.")
    if any(not section.text for section in sections):
        raise ValueError("Page sections must contain text.")
    return PageDocument(
        title=title,
        original_url=page.original_url,
        canonical_url=canonical_url,
        fetched_at=page.fetched_at,
        content_hash=page.content_hash,
        sections=sections,
    )


def read_scraped_jsonl(path: Path) -> list[PageDocument]:
    """Parse each JSONL row and report safe path and line diagnostics."""
    documents: list[PageDocument] = []
    try:
        source = path.open("r", encoding="utf-8")
    except OSError as exc:
        raise ScrapedDataError(f"Could not read scraper file {path}.") from exc
    with source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                page = ScrapedPage.model_validate(json.loads(line))
                documents.append(normalize_page(page))
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                raise ScrapedDataError(
                    f"Invalid scraper record at {path}:{line_number} "
                    f"({type(exc).__name__})."
                ) from exc
    return documents
