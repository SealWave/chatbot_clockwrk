from __future__ import annotations

from collections.abc import AsyncIterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.config import Settings
from content.llm import (
    LLMConfigurationError,
    LLMProviderError,
    LLMProviderTimeoutError,
    Message,
    OpenAICompatibleProvider,
)


def make_client() -> MagicMock:
    client = MagicMock()
    client.chat.completions.create = AsyncMock()
    client.close = AsyncMock()
    return client


def make_settings(**updates: object) -> Settings:
    return Settings(_env_file=None, llm_api_key="test-gemini-key", **updates)


def test_provider_requires_key_and_model() -> None:
    with pytest.raises(LLMConfigurationError):
        OpenAICompatibleProvider(Settings(_env_file=None))


def test_complete_uses_configured_gemini_endpoint_model_and_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = make_client()
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Grounded answer."))]
    )
    client.chat.completions.create.return_value = response
    captured: dict[str, object] = {}

    def make_openai(**kwargs: object) -> MagicMock:
        captured.update(kwargs)
        return client

    monkeypatch.setattr("content.llm.AsyncOpenAI", make_openai)
    provider = OpenAICompatibleProvider(make_settings())
    messages: list[Message] = [
        {"role": "system", "content": "grounded"},
        {"role": "user", "content": "question"},
    ]

    import asyncio

    answer = asyncio.run(provider.complete(messages))

    assert answer == "Grounded answer."
    assert captured["base_url"] == (
        "https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    assert captured["api_key"] == "test-gemini-key"
    client.chat.completions.create.assert_awaited_once_with(
        model="gemini-3.5-flash-lite", messages=messages, stream=False
    )


def test_complete_maps_timeout_and_provider_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = make_client()
    client.chat.completions.create.side_effect = TimeoutError("private timeout")
    monkeypatch.setattr("content.llm.AsyncOpenAI", lambda **kwargs: client)
    provider = OpenAICompatibleProvider(make_settings())

    import asyncio

    with pytest.raises(LLMProviderTimeoutError):
        asyncio.run(provider.complete([]))

    client.chat.completions.create.side_effect = RuntimeError("private provider detail")
    with pytest.raises(LLMProviderError):
        asyncio.run(provider.complete([]))


class FakeStream:
    def __init__(self, chunks: list[str]) -> None:
        self._chunks = chunks

    async def __aenter__(self) -> FakeStream:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    def __aiter__(self) -> AsyncIterator[SimpleNamespace]:
        async def chunks() -> AsyncIterator[SimpleNamespace]:
            for value in self._chunks:
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content=value))]
                )

        return chunks()


def test_stream_yields_nonempty_model_deltas(monkeypatch: pytest.MonkeyPatch) -> None:
    client = make_client()
    client.chat.completions.create.return_value = FakeStream(["A", "", "B"])
    monkeypatch.setattr("content.llm.AsyncOpenAI", lambda **kwargs: client)
    provider = OpenAICompatibleProvider(make_settings())

    import asyncio

    async def collect() -> list[str]:
        return [item async for item in provider.stream([])]

    assert asyncio.run(collect()) == ["A", "B"]


def test_close_closes_only_owned_client(monkeypatch: pytest.MonkeyPatch) -> None:
    owned = make_client()
    monkeypatch.setattr("content.llm.AsyncOpenAI", lambda **kwargs: owned)
    provider = OpenAICompatibleProvider(make_settings())

    import asyncio

    asyncio.run(provider.close())
    owned.close.assert_awaited_once()

    supplied = make_client()
    monkeypatch.setattr("content.llm.AsyncOpenAI", lambda **kwargs: supplied)
    borrowed_provider = OpenAICompatibleProvider(
        make_settings(), http_client=MagicMock()
    )
    asyncio.run(borrowed_provider.close())
    supplied.close.assert_not_awaited()
