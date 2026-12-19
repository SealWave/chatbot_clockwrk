from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest
from pydantic import ValidationError

from content.scraper_schema import (
    ScrapedDataError,
    ScrapedPage,
    ScrapedSection,
    canonical_page_hash,
    normalize_page,
    read_scraped_jsonl,
)

URL = "https://clockwrk.io/services#pricing"


def record(**updates: object) -> dict[str, object]:
    section = ScrapedSection(
        heading="Pricing",
        text="Plans\tstart here.\n\n  Contact the team.",
        source_url=URL,
    )
    page: dict[str, object] = {
        "schema_version": 1,
        "title": "Clockwrk Services",
        "original_url": URL,
        "canonical_url": "https://clockwrk.io/services",
        "fetched_at": "2026-12-19T10:00:00+00:00",
        "content_hash": canonical_page_hash(
            "Clockwrk Services", "https://clockwrk.io/services", [section]
        ),
        "sections": [section.model_dump()],
    }
    page.update(updates)
    return page


def test_normalize_page_keeps_sources_and_paragraph_structure() -> None:
    page = ScrapedPage.model_validate(record())
    document = normalize_page(page)

    assert document.sections[0].text == "Plans start here.\n\nContact the team."
    assert document.sections[0].source_url == URL
    assert document.canonical_url == "https://clockwrk.io/services"


def test_hash_uses_normalized_unicode_and_section_order() -> None:
    decomposed = unicodedata.normalize("NFD", "Café")
    section = ScrapedSection(heading="", text=" A\tB ", source_url=URL)
    assert canonical_page_hash("Café", "https://clockwrk.io", [section]) == (
        canonical_page_hash(decomposed, "https://clockwrk.io", [section])
    )


@pytest.mark.parametrize(
    "updates",
    [
        {"schema_version": 2},
        {"content_hash": "A" * 64},
        {"original_url": "https://evil.example"},
        {"canonical_url": "https://clockwrk.io/other"},
        {"title": "   "},
        {"sections": []},
        {"fetched_at": "2026-12-19T10:00:00"},
    ],
)
def test_rejects_invalid_scraped_page(updates: dict[str, object]) -> None:
    with pytest.raises((ValueError, ValidationError)):
        normalize_page(ScrapedPage.model_validate(record(**updates)))


def test_rejects_hash_mismatch_without_page_content_in_error() -> None:
    value = record(content_hash="0" * 64)
    with pytest.raises(ValueError, match="hash"):
        normalize_page(ScrapedPage.model_validate(value))


def test_reads_fixture_and_reports_jsonl_line(tmp_path: Path) -> None:
    fixture = Path(__file__).parent / "fixtures" / "scraped_pages_v1.jsonl"
    assert len(read_scraped_jsonl(fixture)) == 1

    bad = tmp_path / "bad.jsonl"
    bad.write_text("\nnot-json\n", encoding="utf-8")
    with pytest.raises(ScrapedDataError, match=r"bad.jsonl:2"):
        read_scraped_jsonl(bad)


def test_reader_errors_do_not_include_page_text(tmp_path: Path) -> None:
    bad = tmp_path / "unsafe.jsonl"
    bad.write_text(json.dumps(record(title="PRIVATE PAGE BODY")), encoding="utf-8")
    with pytest.raises(ScrapedDataError) as error:
        read_scraped_jsonl(bad)
    assert "PRIVATE PAGE BODY" not in str(error.value)
