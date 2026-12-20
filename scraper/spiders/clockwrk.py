"""Scrapy spider restricted to Clockwrk's homepage and services page."""

from __future__ import annotations

from collections.abc import Iterator
from urllib.parse import urlsplit

from scrapy import Request, Spider
from scrapy.http import Response

from content.extract import extract_document
from content.models import PageDocument
from content.scraper_schema import ScrapedSection, canonical_page_hash

HOME_URL = "https://clockwrk.io/"
SERVICES_URL = "https://clockwrk.io/services"
SOURCE_FRAGMENTS = {
    "process": "https://clockwrk.io/#process",
    "pricing": "https://clockwrk.io/#pricing",
    "faq": "https://clockwrk.io/#faq",
}


class ClockwrkSpider(Spider):
    """Extract only the verified public homepage and services page."""

    name = "clockwrk"
    allowed_domains = ["clockwrk.io"]
    start_urls = [HOME_URL]

    def parse(self, response: Response) -> Iterator[Request | dict[str, object]]:
        """Yield one record and, from home, only the allowed services link."""
        page_url = _allowed_page_url(response.url)
        if page_url is None:
            return

        document = extract_document(response, SOURCE_FRAGMENTS)
        yield _document_item(document)

        if page_url == HOME_URL:
            discovered_services = _find_services_navigation_link(response)
            if discovered_services is not None:
                yield Request(url=discovered_services, callback=self.parse)


def _allowed_page_url(value: str) -> str | None:
    parsed = urlsplit(value)
    try:
        port = parsed.port
    except ValueError:
        return None
    path = parsed.path.rstrip("/") or "/"
    if (
        parsed.scheme != "https"
        or parsed.hostname != "clockwrk.io"
        or port not in {None, 443}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        return None
    if path == "/":
        return HOME_URL
    if path == "/services":
        return SERVICES_URL
    return None


def _find_services_navigation_link(response: Response) -> str | None:
    for anchor in response.css("nav a[href], header a[href], a[href]"):
        href = anchor.attrib.get("href", "")
        target = _allowed_page_url(response.urljoin(href))
        if target == SERVICES_URL:
            return target
    return None


def _document_item(document: PageDocument) -> dict[str, object]:
    sections = [
        ScrapedSection(
            heading=section.heading,
            text=section.text,
            source_url=section.source_url,
        )
        for section in document.sections
        if section.text.strip()
    ]
    if not sections:
        raise ValueError("Scraped page contained no indexable text sections.")
    return {
        "schema_version": 1,
        "title": document.title,
        "original_url": document.original_url,
        "canonical_url": document.canonical_url,
        "fetched_at": document.fetched_at.isoformat(),
        "content_hash": canonical_page_hash(
            document.title, document.canonical_url, sections
        ),
        "sections": [
            {
                "heading": section.heading,
                "text": section.text,
                "source_url": section.source_url,
            }
            for section in sections
        ],
    }
