"""Provider-independent contracts for evidence retrieval."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from content.models import Chunk


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A source-preserving chunk with a normalized relevance score."""

    chunk: Chunk
    relevance: float

    def __post_init__(self) -> None:
        """Reject scores that cannot be compared to the configured threshold."""
        if not math.isfinite(self.relevance) or not 0.0 <= self.relevance <= 1.0:
            raise ValueError("Retrieval relevance must be a finite value in [0, 1].")


class Retriever(Protocol):
    """Contract implemented by the future vector index adapter."""

    @property
    def ready(self) -> bool:
        """Return whether the backing index is available for queries."""
        ...

    async def retrieve(self, question: str, *, top_k: int) -> Sequence[RetrievedChunk]:
        """Return chunks with relevance normalized so higher scores are better."""
        ...
