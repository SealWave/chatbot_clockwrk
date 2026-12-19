"""Lazy local Sentence Transformers embedding generation."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, cast

from app.config import Settings


class EmbeddingModel(Protocol):
    """Model API used by :class:`Embedder`."""

    def encode(
        self,
        sentences: Sequence[str],
        *,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
    ) -> Iterable[Iterable[float]]:
        """Encode each input sentence as a numeric vector."""

    def encode_document(
        self,
        sentences: Sequence[str],
        *,
        batch_size: int,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
    ) -> Iterable[Iterable[float]]:
        """Encode passages using a retrieval-specific document prompt."""

    def encode_query(
        self,
        sentences: Sequence[str],
        *,
        batch_size: int,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
    ) -> Iterable[Iterable[float]]:
        """Encode questions using a retrieval-specific query prompt."""


ModelFactory = Callable[[str], EmbeddingModel]


@dataclass(slots=True)
class Embedder:
    """Load one Sentence Transformers model on demand and normalize its output."""

    model_name: str | None = None
    model_factory: ModelFactory | None = field(default=None, repr=False)
    batch_size: int | None = None
    _model: EmbeddingModel | None = field(default=None, init=False, repr=False)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Backward-compatible alias for document embeddings."""
        return self.embed_documents(texts)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Create locally normalized vectors for document passages."""
        return self._embed(texts, "document")

    def embed_query(self, text: str) -> list[float]:
        """Create one locally normalized vector for a visitor question."""
        vectors = self._embed([text], "query")
        return vectors[0]

    def _embed(self, texts: Sequence[str], kind: str) -> list[list[float]]:
        """Encode and validate a batch of texts."""
        if not texts:
            return []
        model = self._get_model()
        settings = Settings()
        batch_size = self.batch_size or settings.embedding_batch_size
        method_name = "encode_query" if kind == "query" else "encode_document"
        method = getattr(model, method_name, None)
        if not callable(method):
            method = model.encode
        try:
            raw_vectors = cast(Any, method)(
                list(texts),
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=False,
            )
        except TypeError:
            # Keep compatibility with minimal injected models exposing only encode.
            raw_vectors = model.encode(
                list(texts), normalize_embeddings=True, convert_to_numpy=False
            )
        vectors: list[list[float]] = []
        dimensions: int | None = None
        for raw_vector in raw_vectors:
            vector = [float(value) for value in raw_vector]
            if not vector or any(not math.isfinite(value) for value in vector):
                raise ValueError(
                    "The embedding model returned an invalid embedding vector."
                )
            if dimensions is None:
                dimensions = len(vector)
            elif len(vector) != dimensions:
                raise ValueError("The embedding model returned mismatched dimensions.")
            norm = math.sqrt(sum(value * value for value in vector))
            if norm == 0:
                raise ValueError(
                    "The embedding model returned a zero embedding vector."
                )
            vectors.append([value / norm for value in vector])
        if len(vectors) != len(texts):
            raise ValueError(
                "The embedding model returned a different number of vectors "
                "than inputs."
            )
        return vectors

    def _get_model(self) -> EmbeddingModel:
        if self._model is not None:
            return self._model
        model_name = self.model_name or Settings().embedding_model
        if self.model_factory is not None:
            self._model = self.model_factory(model_name)
            return self._model
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

            self._model = cast(
                EmbeddingModel,
                SentenceTransformer(model_name, device="cpu"),
            )
            return self._model
        except Exception as exc:
            raise RuntimeError(
                f"Could not load embedding model '{model_name}'. Install the "
                "indexing extra and check model availability."
            ) from exc
