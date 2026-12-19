"""Heading-aware token chunking with deterministic IDs and overlap."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from functools import lru_cache
from typing import Protocol, cast

from app.config import Settings
from content.models import Chunk, PageDocument


class Tokenizer(Protocol):
    """Small interface shared by Hugging Face and deterministic test tokenizers."""

    def encode(self, text: str, add_special_tokens: bool = True) -> Sequence[int]:
        """Return token IDs for text."""

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        """Return readable text for a token-ID sequence."""


@lru_cache(maxsize=4)
def _load_tokenizer(model_name: str) -> Tokenizer:
    """Load and cache the selected local embedding model's tokenizer."""
    try:
        from transformers import AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Install sentence-transformers to chunk content with the "
            "embedding tokenizer."
        ) from exc
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return cast(Tokenizer, tokenizer)


def chunk_document(
    document: PageDocument,
    target_tokens: int | None = None,
    overlap_tokens: int | None = None,
    *,
    tokenizer: Tokenizer | None = None,
    model_name: str | None = None,
) -> list[Chunk]:
    """Split page sections at sentence boundaries while retaining provenance.

    Short question and answer sections remain together. Longer sections carry the
    same heading into each chunk and include a trailing token overlap.
    """
    settings = Settings()
    target_tokens = (
        target_tokens if target_tokens is not None else settings.chunk_target_tokens
    )
    overlap_tokens = (
        overlap_tokens if overlap_tokens is not None else settings.chunk_overlap_tokens
    )
    if target_tokens <= 0:
        raise ValueError("target_tokens must be greater than zero.")
    if overlap_tokens < 0 or overlap_tokens >= target_tokens:
        raise ValueError("overlap_tokens must be in [0, target_tokens).")

    if not document.sections:
        return []
    active_tokenizer = tokenizer or _load_tokenizer(
        model_name or settings.embedding_model
    )
    chunks: list[Chunk] = []

    for section in document.sections:
        heading = section.heading.strip()
        heading_token_count = _token_count(heading, active_tokenizer) if heading else 0
        body_budget = max(1, target_tokens - heading_token_count)
        sentence_units = _sentence_units(section.text)
        word_units: list[str] = []
        for unit in sentence_units:
            word_units.extend(_split_long_unit(unit, body_budget, active_tokenizer))

        bodies = _pack_units(
            word_units,
            max_tokens=body_budget,
            overlap_tokens=overlap_tokens,
            tokenizer=active_tokenizer,
        )
        if not bodies and heading:
            bodies = [""]

        for body in bodies:
            chunk_text = f"{heading}\n{body}".strip()
            chunk_index = len(chunks)
            chunk_id = _stable_chunk_id(
                chunk_text=chunk_text,
                source_url=section.source_url,
                page_title=document.title,
                heading=heading,
                chunk_index=chunk_index,
            )
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    text=chunk_text,
                    source_url=section.source_url,
                    page_title=document.title,
                    section_heading=heading,
                    chunk_index=chunk_index,
                )
            )
    return chunks


def _token_count(text: str, tokenizer: Tokenizer) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def _sentence_units(text: str) -> list[str]:
    units: list[str] = []
    for paragraph in text.splitlines():
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph.strip()):
            normalized = sentence.strip()
            if normalized:
                units.append(normalized)
    return units


def _split_long_unit(unit: str, max_tokens: int, tokenizer: Tokenizer) -> list[str]:
    if _token_count(unit, tokenizer) <= max_tokens:
        return [unit]

    words = unit.split()
    split_units: list[str] = []
    for word in words:
        if _token_count(word, tokenizer) <= max_tokens:
            split_units.append(word)
            continue
        token_ids = tokenizer.encode(word, add_special_tokens=False)
        for start in range(0, len(token_ids), max_tokens):
            decoded = tokenizer.decode(
                token_ids[start : start + max_tokens], skip_special_tokens=True
            ).strip()
            if decoded:
                split_units.append(decoded)
    return split_units


def _pack_units(
    units: list[str],
    max_tokens: int,
    overlap_tokens: int,
    tokenizer: Tokenizer,
) -> list[str]:
    if not units:
        return []

    packed: list[str] = []
    current: list[str] = []
    for unit in units:
        candidate = " ".join((*current, unit)).strip()
        if not current or _token_count(candidate, tokenizer) <= max_tokens:
            current.append(unit)
            continue

        packed.append(" ".join(current).strip())
        overlap = _tail_overlap(" ".join(current), overlap_tokens, tokenizer)
        overlap = _trim_overlap(overlap, unit, max_tokens, tokenizer)
        current = [overlap] if overlap else []
        current.append(unit)

    if current:
        packed.append(" ".join(current).strip())
    return packed


def _tail_overlap(text: str, max_tokens: int, tokenizer: Tokenizer) -> str:
    if max_tokens == 0:
        return ""
    words = text.split()
    for start in range(len(words)):
        candidate = " ".join(words[start:])
        if _token_count(candidate, tokenizer) <= max_tokens:
            return candidate
    return ""


def _trim_overlap(
    overlap: str, next_unit: str, max_tokens: int, tokenizer: Tokenizer
) -> str:
    words = overlap.split()
    while (
        words and _token_count(f"{' '.join(words)} {next_unit}", tokenizer) > max_tokens
    ):
        words.pop(0)
    return " ".join(words)


def _stable_chunk_id(
    chunk_text: str,
    source_url: str,
    page_title: str,
    heading: str,
    chunk_index: int,
) -> str:
    identity = "\0".join(
        (source_url, page_title, heading, str(chunk_index), chunk_text)
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()
