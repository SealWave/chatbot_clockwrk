"""Lazy local Sentence Transformers embedding generation."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Protocol, cast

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


ModelFactory = Callable[[str], EmbeddingModel]


@dataclass(slots=True)
class Embedder:
    """Load one Sentence Transformers model on demand and normalize its output."""

    model_name: str | None = None
    model_factory: ModelFactory | None = field(default=None, repr=False)
    _model: EmbeddingModel | None = field(default=None, init=False, repr=False)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Create locally normalized vectors for a batch of texts.

        Empty input returns immediately without loading the model.
        """
        if not texts:
            return []
        model = self._get_model()
        raw_vectors = model.encode(
            list(texts), normalize_embeddings=True, convert_to_numpy=False
        )
        vectors: list[list[float]] = []
        for raw_vector in raw_vectors:
            vector = [float(value) for value in raw_vector]
            if not vector or any(not math.isfinite(value) for value in vector):
                raise ValueError(
                    "The embedding model returned an invalid embedding vector."
                )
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
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Install sentence-transformers to use local embeddings."
            ) from exc
        self._model = cast(
            EmbeddingModel,
            SentenceTransformer(model_name, device="cpu"),
        )
        return self._model
