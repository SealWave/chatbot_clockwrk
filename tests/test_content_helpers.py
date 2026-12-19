from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import UTC, datetime

import pytest

from content.chunking import chunk_document
from content.embeddings import Embedder
from content.models import PageDocument, PageSection

SOURCE_URL = "https://clockwrk.io/services#pricing"


class WhitespaceTokenizer:
    def encode(self, text: str, add_special_tokens: bool = True) -> Sequence[int]:
        return list(range(len(text.split())))

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(token_id) for token_id in token_ids)


def document() -> PageDocument:
    return PageDocument(
        title="Clockwrk Services",
        original_url=SOURCE_URL,
        canonical_url=SOURCE_URL,
        fetched_at=datetime(2026, 12, 19, tzinfo=UTC),
        content_hash="digest",
        sections=(
            PageSection(
                heading="Pricing",
                text="Clockwrk offers monthly service. Pricing is listed on the page.",
                source_url=SOURCE_URL,
            ),
        ),
    )


def test_chunking_uses_shared_page_models_and_preserves_citations() -> None:
    chunks = chunk_document(
        document(),
        target_tokens=5,
        overlap_tokens=1,
        tokenizer=WhitespaceTokenizer(),
    )

    assert len(chunks) > 1
    assert all(chunk.source_url == SOURCE_URL for chunk in chunks)
    assert all(chunk.page_title == "Clockwrk Services" for chunk in chunks)
    assert all(chunk.section_heading == "Pricing" for chunk in chunks)
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)


@pytest.mark.parametrize(("target_tokens", "overlap_tokens"), [(0, 0), (4, -1), (4, 4)])
def test_chunking_rejects_invalid_token_budgets(
    target_tokens: int, overlap_tokens: int
) -> None:
    with pytest.raises(ValueError):
        chunk_document(
            document(),
            target_tokens=target_tokens,
            overlap_tokens=overlap_tokens,
            tokenizer=WhitespaceTokenizer(),
        )


class FakeEmbeddingModel:
    def __init__(self, vectors: Iterable[Iterable[float]]) -> None:
        self.vectors = list(vectors)

    def encode(
        self,
        sentences: Sequence[str],
        *,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
    ) -> Iterable[Iterable[float]]:
        del sentences, normalize_embeddings, convert_to_numpy
        return self.vectors


def test_embedder_normalizes_vectors_and_uses_configured_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = FakeEmbeddingModel([[3, 4]])
    selected_models: list[str] = []

    def make_model(name: str) -> FakeEmbeddingModel:
        selected_models.append(name)
        return model

    monkeypatch.setenv("EMBEDDING_MODEL", "test-configured-model")
    embedder = Embedder(model_factory=make_model)

    assert embedder.embed_texts(["clockwrk"])[0] == pytest.approx([0.6, 0.8])
    assert selected_models == ["test-configured-model"]


@pytest.mark.parametrize("vector", [[], [0, 0], [float("inf"), 1]])
def test_embedder_rejects_invalid_vectors(vector: list[float]) -> None:
    embedder = Embedder(model_factory=lambda _: FakeEmbeddingModel([vector]))

    with pytest.raises(ValueError):
        embedder.embed_texts(["clockwrk"])
