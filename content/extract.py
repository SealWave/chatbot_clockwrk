"""Extract readable, section-aware text from approved Clockwrk page responses."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from html import unescape
from urllib.parse import urlsplit

from parsel import Selector
from scrapy.http import Response

from app.content.models import PageDocument, PageSection

CONTENT_BLOCKS = "h1,h2,h3,h4,h5,h6,p,li,dt,dd,summary"
IGNORED_ELEMENTS = (
    "script,style,nav,footer,aside,noscript,svg,form,[hidden],[aria-hidden='true']"
)
HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6", "summary"}
ALLOWED_PATHS = {"/", "/services"}


def extract_document(
    response: Response, source_fragments: dict[str, str]
) -> PageDocument:
    """Extract page text, section citations, canonical metadata, and content hash.

    Args:
        response: Scrapy response for the homepage or services page.
        source_fragments: Mapping from homepage fragment IDs to citation URLs.

    Returns:
        An immutable normalized page record.
    """
    canonical_url = _canonical_url(response)
    title = _page_title(response)
    fragment_urls = {
        key.lstrip("#").lower(): value for key, value in source_fragments.items()
    }
    faq_url = fragment_urls.get("faq", canonical_url)
    structured_faq = _extract_faq_structured_data(response, faq_url)
    content_root = _content_root(response)
    _remove_ignored_elements(content_root)

    sections: list[PageSection] = []
    current_heading = ""
    current_source_url = canonical_url
    current_text: list[str] = []

    def flush_section() -> None:
        text = "\n".join(current_text).strip()
        if current_heading or text:
            sections.append(
                PageSection(
                    heading=current_heading,
                    text=text,
                    source_url=current_source_url,
                )
            )

    for node in content_root.css(CONTENT_BLOCKS):
        if _is_nested_block(node):
            continue
        text = _clean_text(
            " ".join(node.xpath(".//text()[normalize-space()]").getall())
        )
        if not text:
            continue

        tag = node.root.tag.lower() if isinstance(node.root.tag, str) else ""
        node_source = _source_url_for(node, canonical_url, fragment_urls)
        if tag in HEADING_TAGS:
            flush_section()
            current_heading = text
            current_text.clear()
            current_source_url = node_source
        else:
            if node_source != current_source_url:
                flush_section()
                current_source_url = node_source
            current_text.append(text)

    flush_section()
    sections.extend(structured_faq)
    content_hash = _content_hash(title, sections)

    return PageDocument(
        title=title,
        original_url=response.url,
        canonical_url=canonical_url,
        fetched_at=datetime.now(UTC),
        content_hash=content_hash,
        sections=tuple(sections),
    )


def _page_title(response: Response) -> str:
    title = response.css("title::text").get()
    if title and title.strip():
        return _clean_text(title)
    heading = response.css("main h1::text, body h1::text").get()
    return _clean_text(heading or "Clockwrk")


def _content_root(response: Response) -> Selector:
    main = response.css("main")
    if main:
        return main[0]
    body = response.css("body")
    if body:
        return body[0]
    html = response.css("html")
    if html:
        return html[0]
    return Selector(text=response.text)


def _remove_ignored_elements(root: Selector) -> None:
    for element in root.css(IGNORED_ELEMENTS):
        element.root.drop_tree()


def _is_nested_block(node: Selector) -> bool:
    return bool(
        node.xpath(
            "ancestor::p | ancestor::li | ancestor::dt | ancestor::dd "
            "| ancestor::summary"
        )
    )


def _source_url_for(
    node: Selector,
    fallback_url: str,
    fragment_urls: dict[str, str],
) -> str:
    fragment_id = node.xpath("ancestor-or-self::*[@id][1]/@id").get()
    if fragment_id is None:
        return fallback_url
    return fragment_urls.get(fragment_id.strip().lower(), fallback_url)


def _clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _canonical_url(response: Response) -> str:
    candidate = response.css('link[rel~="canonical"]::attr(href)').get()
    if candidate:
        absolute = response.urljoin(candidate)
        normalized = _normalize_allowed_url(absolute)
        if normalized is not None:
            return normalized
    normalized_original = _normalize_allowed_url(response.url)
    return normalized_original or response.url


def _normalize_allowed_url(value: str) -> str | None:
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
        or path not in ALLOWED_PATHS
    ):
        return None
    return f"https://clockwrk.io{path if path != '/' else '/'}"


def _content_hash(title: str, sections: list[PageSection]) -> str:
    pieces = [title]
    for section in sections:
        pieces.extend((section.heading, section.text, section.source_url))
    return hashlib.sha256("\n".join(pieces).encode("utf-8")).hexdigest()


def _extract_faq_structured_data(
    response: Response, source_url: str
) -> list[PageSection]:
    sections: list[PageSection] = []
    scripts = response.css('script[type="application/ld+json"]::text').getall()
    for script_text in scripts:
        try:
            payload: object = json.loads(script_text)
        except (json.JSONDecodeError, TypeError):
            continue
        for node in _walk_jsonld(payload):
            if not _type_contains(node.get("@type"), "FAQPage"):
                continue
            entities = node.get("mainEntity")
            for entity in entities if isinstance(entities, list) else [entities]:
                if not isinstance(entity, dict):
                    continue
                question = entity.get("name")
                if not isinstance(question, str):
                    continue
                answers = entity.get("acceptedAnswer")
                answer_items = answers if isinstance(answers, list) else [answers]
                answer_texts: list[str] = []
                for answer_item in answer_items:
                    if not isinstance(answer_item, dict):
                        continue
                    answer_text = answer_item.get("text")
                    if isinstance(answer_text, str):
                        answer_texts.append(_structured_text(answer_text))
                answer = " ".join(text for text in answer_texts if text)
                normalized_question = _clean_text(question)
                if normalized_question and answer:
                    sections.append(
                        PageSection(
                            heading=normalized_question,
                            text=answer,
                            source_url=source_url,
                        )
                    )
    return sections


def _walk_jsonld(value: object) -> list[dict[str, object]]:
    if isinstance(value, dict):
        result = [value]
        for child in value.values():
            result.extend(_walk_jsonld(child))
        return result
    if isinstance(value, list):
        result = []
        for child in value:
            result.extend(_walk_jsonld(child))
        return result
    return []


def _type_contains(value: object, type_name: str) -> bool:
    if isinstance(value, str):
        return value == type_name or value.endswith(f"/{type_name}")
    if isinstance(value, list):
        return any(_type_contains(item, type_name) for item in value)
    return False


def _structured_text(value: str) -> str:
    selector = Selector(text=f"<div>{value}</div>")
    for element in selector.css("script,style"):
        element.root.drop_tree()
    text = " ".join(selector.xpath("//div//text()").getall())
    text_without_punctuation_spaces = re.sub(r"\s+([.,!?;:])", r"\1", text)
    return _clean_text(unescape(text_without_punctuation_spaces))
