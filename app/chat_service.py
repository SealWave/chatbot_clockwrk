"""Business-level contracts and greeting-first chat behavior."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal, Protocol

ChatEventType = Literal["delta", "sources", "done", "error"]
GREETING_TEXT = (
    "Hi there! I'm the Clockwrk assistant. What would you like to know? Try asking: "
    "What services do you offer? What are your plans and pricing? How does Clockwrk "
    "work? How quickly do requests take? Can I pause or cancel?"
)
GREETING_PHRASES = frozenset(
    {"hi", "hello", "hey", "good morning", "good afternoon", "good evening"}
)


@dataclass(frozen=True, slots=True)
class ChatSource:
    """A source reference returned by a future knowledge provider."""

    url: str
    page_title: str
    section_heading: str


@dataclass(frozen=True, slots=True)
class ChatAnswer:
    """One completed answer and the trusted sources that support it."""

    text: str
    sources: tuple[ChatSource, ...] = ()
    refused: bool = False


@dataclass(frozen=True, slots=True)
class ChatEvent:
    """One event emitted while a response is streamed to the client."""

    event: ChatEventType
    text: str | None = None
    sources: tuple[ChatSource, ...] | None = None
    message: str | None = None


@dataclass(frozen=True, slots=True)
class ChatReadiness:
    """Provider and index readiness used by the health endpoint."""

    provider_configured: bool
    index_ready: bool
    retrieval_top_k: int


class ChatServiceError(Exception):
    """Base exception for safe chat-service error translation."""


class KnowledgeUnavailableError(ChatServiceError):
    """Raised when no knowledge provider or searchable index is available."""


class ChatProviderTimeoutError(ChatServiceError):
    """Raised when a configured model provider does not answer in time."""


class ChatProviderError(ChatServiceError):
    """Raised when a configured model provider cannot complete a request."""


class KnowledgeProvider(Protocol):
    """Contract for a future RAG and LLM implementation."""

    @property
    def readiness(self) -> ChatReadiness:
        """Return provider and index readiness."""
        ...

    async def answer(self, question: str) -> ChatAnswer:
        """Return one answer for a question that is not a greeting."""
        ...

    def stream(self, question: str) -> AsyncIterator[ChatEvent]:
        """Return response events for a question that is not a greeting."""
        ...


class ChatService(Protocol):
    """Application-facing interface consumed by the HTTP routes."""

    @property
    def readiness(self) -> ChatReadiness:
        """Return the readiness reported by the backing knowledge provider."""
        ...

    async def answer(self, question: str) -> ChatAnswer:
        """Answer one question, handling greetings before knowledge search."""
        ...

    def stream(self, question: str) -> AsyncIterator[ChatEvent]:
        """Stream answer events, handling greetings before knowledge search."""
        ...


class UnavailableKnowledgeProvider:
    """Default provider used until the RAG and LLM implementations are supplied."""

    def __init__(self, retrieval_top_k: int) -> None:
        """Create an unavailable provider with the configured retrieval limit."""
        self._readiness = ChatReadiness(
            provider_configured=False,
            index_ready=False,
            retrieval_top_k=retrieval_top_k,
        )

    @property
    def readiness(self) -> ChatReadiness:
        """Return degraded readiness without exposing provider configuration."""
        return self._readiness

    async def answer(self, question: str) -> ChatAnswer:
        """Raise because no knowledge provider is configured."""
        raise KnowledgeUnavailableError("Knowledge provider is not configured.")

    def stream(self, question: str) -> AsyncIterator[ChatEvent]:
        """Raise before an SSE response starts when knowledge is unavailable."""
        raise KnowledgeUnavailableError("Knowledge provider is not configured.")


class GreetingFirstChatService:
    """Answer greetings locally and delegate other messages to a provider."""

    def __init__(self, provider: KnowledgeProvider) -> None:
        """Store the knowledge provider used for non-greeting questions."""
        self._provider = provider

    @property
    def readiness(self) -> ChatReadiness:
        """Return readiness reported by the knowledge provider."""
        return self._provider.readiness

    async def answer(self, question: str) -> ChatAnswer:
        """Return a greeting or delegate the original question to the provider."""
        greeting = _match_greeting(question)
        if greeting is not None:
            return ChatAnswer(text=greeting)
        return await self._provider.answer(question)

    def stream(self, question: str) -> AsyncIterator[ChatEvent]:
        """Stream a local greeting or delegate streaming to the provider."""
        greeting = _match_greeting(question)
        if greeting is None:
            return self._provider.stream(question)
        return self._stream_greeting(greeting)

    async def _stream_greeting(self, text: str) -> AsyncIterator[ChatEvent]:
        """Yield a greeting in short deltas followed by a completion event."""
        for offset in range(0, len(text), 18):
            yield ChatEvent(event="delta", text=text[offset : offset + 18])
        yield ChatEvent(event="done")


def _match_greeting(question: str) -> str | None:
    """Return the greeting reply for an exact greeting phrase, if present."""
    normalized = question.casefold().strip().strip(".,!?;:")
    return GREETING_TEXT if normalized in GREETING_PHRASES else None
