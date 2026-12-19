"""OpenAI-compatible async model provider and its shared message protocol."""

from collections.abc import AsyncIterator, Sequence
from typing import Literal, Protocol, TypedDict, cast

import httpx
from openai import APITimeoutError, AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

from app.config import Settings


class Message(TypedDict):
    """One system or user message sent to the runtime model."""

    role: Literal["system", "user"]
    content: str


class LLMProvider(Protocol):
    """Async completion interface implemented by the provider adapter."""

    async def complete(self, messages: Sequence[Message]) -> str:
        """Return a complete model response."""

    def stream(self, messages: Sequence[Message]) -> AsyncIterator[str]:
        """Yield model response deltas."""


class LLMConfigurationError(RuntimeError):
    """Raised when runtime model settings are incomplete."""


class LLMProviderError(RuntimeError):
    """Raised with a safe message when the model provider fails."""


class LLMProviderTimeoutError(LLMProviderError):
    """Raised when the configured provider exceeds its request timeout."""


class OpenAICompatibleProvider:
    """Use the official async OpenAI client with a configurable compatible API."""

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        base_url = settings.llm_base_url
        api_key = settings.llm_api_key
        model = settings.llm_model
        if base_url is None:
            raise LLMConfigurationError("LLM_BASE_URL is required.")
        if api_key is None:
            raise LLMConfigurationError("LLM_API_KEY is required.")
        if model is None:
            raise LLMConfigurationError("LLM_MODEL is required.")
        secret = api_key.get_secret_value()

        self.model = model
        self._owns_client = http_client is None
        self._client = AsyncOpenAI(
            api_key=secret,
            base_url=base_url,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,
            http_client=http_client,
        )

    async def complete(self, messages: Sequence[Message]) -> str:
        """Return one assistant response without logging prompts or credentials."""
        try:
            response = await self._client.chat.completions.create(
                model=self.model,
                messages=_openai_messages(messages),
                stream=False,
            )
        except (APITimeoutError, httpx.TimeoutException, TimeoutError) as exc:
            raise LLMProviderTimeoutError(
                "The configured model provider timed out."
            ) from exc
        except Exception as exc:
            raise LLMProviderError(
                "The configured model provider returned an error."
            ) from exc
        if not response.choices:
            raise LLMProviderError("The configured model provider returned no answer.")
        return response.choices[0].message.content or ""

    async def stream(self, messages: Sequence[Message]) -> AsyncIterator[str]:
        """Yield non-empty deltas and close the provider response on cancellation."""
        try:
            response = await self._client.chat.completions.create(
                model=self.model,
                messages=_openai_messages(messages),
                stream=True,
            )
            async with response:
                async for event in response:
                    if not event.choices:
                        continue
                    delta = event.choices[0].delta.content
                    if isinstance(delta, str) and delta:
                        yield delta
        except (APITimeoutError, httpx.TimeoutException, TimeoutError) as exc:
            raise LLMProviderTimeoutError(
                "The configured model provider timed out."
            ) from exc
        except Exception as exc:
            raise LLMProviderError(
                "The configured model provider returned an error."
            ) from exc

    async def close(self) -> None:
        """Close the SDK's owned HTTP client when the provider created it."""
        if self._owns_client:
            await self._client.close()


def _openai_messages(messages: Sequence[Message]) -> list[ChatCompletionMessageParam]:
    return cast(list[ChatCompletionMessageParam], list(messages))
