from __future__ import annotations

import importlib.util
from datetime import UTC, datetime

import pytest

from content.models import PageDocument, PageSection
from content.scraper_schema import ScrapedPage, normalize_page


def spider_exporter():
    """Import the optional Scrapy exporter only when its extra is installed."""
    if importlib.util.find_spec("scrapy") is None:
        pytest.skip("Install the scraper extra to test the Scrapy export adapter.")
    from scraper.spiders.clockwrk import _document_item

    return _document_item


def test_spider_item_conforms_to_ingestion_schema() -> None:
    export_item = spider_exporter()
    url = "https://clockwrk.io/services"
    document = PageDocument(
        title="Clockwrk Services",
        original_url=url,
        canonical_url=url,
        fetched_at=datetime(2026, 12, 20, tzinfo=UTC),
        content_hash="legacy extractor digest is replaced",
        sections=(
            PageSection("", "   ", url),
            PageSection("Websites", "Marketing sites built in code.", url),
        ),
    )

    item = export_item(document)
    normalized = normalize_page(ScrapedPage.model_validate(item))

    assert item["schema_version"] == 1
    assert normalized.title == "Clockwrk Services"
    assert len(normalized.sections) == 1
    assert normalized.sections[0].source_url == url


def test_spider_item_rejects_pages_without_indexable_text() -> None:
    export_item = spider_exporter()
    document = PageDocument(
        title="Empty",
        original_url="https://clockwrk.io/services",
        canonical_url="https://clockwrk.io/services",
        fetched_at=datetime(2026, 12, 20, tzinfo=UTC),
        content_hash="unused",
        sections=(PageSection("Heading", " \n ", "https://clockwrk.io/services"),),
    )
    with pytest.raises(ValueError, match="no indexable text"):
        export_item(document)
