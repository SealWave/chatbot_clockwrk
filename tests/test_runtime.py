from __future__ import annotations

from collections.abc import AsyncIterator, Sequence

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import Settings
from app.main import create_local_app
from content.chroma_store import StoredChunk, VectorMatch, VectorRecord
from content.llm import Message


class EmptyStore:
    def count(self) -> int:
        return 0

    def get_page(self, canonical_url: str) -> Sequence[StoredChunk]:
        del canonical_url
        return []

    def get_all_ids(self) -> set[str]:
        return set()

    def get_all(self) -> Sequence[StoredChunk]:
        return []

    def upsert(self, records: Sequence[VectorRecord]) -> None:
        del records

    def query(self, embedding: Sequence[float], *, top_k: int) -> Sequence[VectorMatch]:
        del embedding, top_k
        return []

    def delete(self, ids: Sequence[str]) -> None:
        del ids


class FakeEmbeddingModel:
    def encode(self, sentences: Sequence[str], **_: object) -> list[list[float]]:
        return [[1.0, 0.0] for _ in sentences]

    def encode_query(
        self, sentences: Sequence[str], **kwargs: object
    ) -> list[list[float]]:
        return self.encode(sentences, **kwargs)

    def encode_document(
        self, sentences: Sequence[str], **kwargs: object
    ) -> list[list[float]]:
        return self.encode(sentences, **kwargs)


class FakeLLM:
    closed = False

    async def complete(self, messages: Sequence[Message]) -> str:
        del messages
        return "Clockwrk answer"

    def stream(self, messages: Sequence[Message]) -> AsyncIterator[str]:
        del messages

        async def events() -> AsyncIterator[str]:
            yield "Clockwrk answer"

        return events()

    async def close(self) -> None:
        self.closed = True


def test_local_app_builds_indexed_service_and_greetings_work_without_index() -> None:
    from content.embeddings import Embedder

    settings = Settings(_env_file=None, llm_api_key=SecretStr("test-key"))  # type: ignore[call-arg]
    llm = FakeLLM()
    application = create_local_app(
        settings,
        store=EmptyStore(),
        embedder=Embedder(model_factory=lambda _: FakeEmbeddingModel()),
        llm=llm,
    )
    with TestClient(application) as client:
        greeting = client.post("/api/chat", json={"question": "Good morning"})
        health = client.get("/api/health")

    assert greeting.status_code == 200
    assert "Clockwrk assistant" in greeting.json()["answer"]
    assert health.status_code == 200
    assert health.json()["provider_configured"] is True
    assert health.json()["index_ready"] is False
    assert llm.closed is True


def test_local_app_stays_available_without_configured_key() -> None:
    with TestClient(
        create_local_app(Settings(_env_file=None))  # type: ignore[call-arg]
    ) as client:
        response = client.post("/api/chat", json={"question": "Hello"})
        health = client.get("/api/health")

    assert response.status_code == 200
    assert health.json()["provider_configured"] is False


def test_local_app_falls_back_when_index_extra_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util

    monkeypatch.setattr(importlib.util, "find_spec", lambda _: None)
    settings = Settings(
        _env_file=None, llm_api_key=SecretStr("test-key")
    )  # type: ignore[call-arg]
    with TestClient(create_local_app(settings)) as client:
        health = client.get("/api/health")
    assert health.json()["provider_configured"] is False


def test_local_app_creates_configured_provider_without_network_request() -> None:
    settings = Settings(
        _env_file=None, llm_api_key=SecretStr("test-key")
    )  # type: ignore[call-arg]
    with TestClient(create_local_app(settings, store=EmptyStore())) as client:
        health = client.get("/api/health")
    assert health.json()["provider_configured"] is True
    assert health.json()["index_ready"] is False
