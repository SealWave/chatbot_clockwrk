from __future__ import annotations

import sys
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from types import ModuleType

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


def test_chunking_uses_environment_budget_when_omitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CHUNK_TARGET_TOKENS", "5")
    monkeypatch.setenv("CHUNK_OVERLAP_TOKENS", "1")
    configured = chunk_document(document(), tokenizer=WhitespaceTokenizer())
    explicit = chunk_document(
        document(), target_tokens=5, overlap_tokens=1, tokenizer=WhitespaceTokenizer()
    )
    assert configured == explicit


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

    def encode_document(
        self,
        sentences: Sequence[str],
        *,
        batch_size: int,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
    ) -> Iterable[Iterable[float]]:
        del batch_size, normalize_embeddings, convert_to_numpy
        return self.encode(sentences, normalize_embeddings=True, convert_to_numpy=False)

    def encode_query(
        self,
        sentences: Sequence[str],
        *,
        batch_size: int,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
    ) -> Iterable[Iterable[float]]:
        del batch_size, normalize_embeddings, convert_to_numpy
        return self.encode(sentences, normalize_embeddings=True, convert_to_numpy=False)


class RetrievalEmbeddingModel(FakeEmbeddingModel):
    def __init__(self) -> None:
        super().__init__([[3.0, 4.0]])
        self.calls: list[tuple[str, int]] = []

    def encode_document(
        self,
        sentences: Sequence[str],
        *,
        batch_size: int,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
    ) -> Iterable[Iterable[float]]:
        del normalize_embeddings, convert_to_numpy
        self.calls.append(("document", batch_size))
        return [[3.0, 4.0] for _ in sentences]

    def encode_query(
        self,
        sentences: Sequence[str],
        *,
        batch_size: int,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
    ) -> Iterable[Iterable[float]]:
        del normalize_embeddings, convert_to_numpy
        self.calls.append(("query", batch_size))
        return [[0.0, 2.0] for _ in sentences]


def test_embedder_uses_retrieval_specific_methods_and_reuses_model() -> None:
    model = RetrievalEmbeddingModel()
    constructions: list[str] = []

    def make_model(name: str) -> RetrievalEmbeddingModel:
        constructions.append(name)
        return model

    embedder = Embedder(model_factory=make_model, batch_size=7)

    assert embedder.embed_documents(["Clockwrk"])[0] == pytest.approx([0.6, 0.8])
    assert embedder.embed_query("Who are Clockwrk?") == pytest.approx([0.0, 1.0])
    assert model.calls == [("document", 7), ("query", 7)]
    assert len(constructions) == 1


def test_embedder_empty_input_does_not_load_model() -> None:
    def fail_factory(_: str) -> FakeEmbeddingModel:
        pytest.fail("model loaded")

    embedder = Embedder(model_factory=fail_factory)
    assert embedder.embed_documents([]) == []


def test_embedder_falls_back_to_legacy_encode_signature() -> None:
    class LegacyModel:
        def encode(
            self,
            sentences: Sequence[str],
            *,
            normalize_embeddings: bool,
            convert_to_numpy: bool,
        ) -> list[list[float]]:
            del normalize_embeddings, convert_to_numpy
            return [[3.0, 4.0] for _ in sentences]

    embedder = Embedder(model_factory=lambda _: LegacyModel())  # type: ignore[arg-type]
    assert embedder.embed_query("question") == pytest.approx([0.6, 0.8])


def test_embedder_reports_model_load_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_constructor(*_: object, **__: object) -> FakeEmbeddingModel:
        raise OSError("model files are unavailable")

    fake_module = ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = fail_constructor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    with pytest.raises(RuntimeError, match="Could not load embedding model"):
        Embedder().embed_query("question")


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
