import asyncio
from collections.abc import AsyncIterator

import pytest

from app.chat_service import (
    ChatAnswer,
    ChatEvent,
    ChatReadiness,
    GreetingFirstChatService,
    KnowledgeUnavailableError,
    UnavailableKnowledgeProvider,
)


class FailIfCalledProvider:
    """Knowledge provider that makes accidental greeting searches fail tests."""

    @property
    def readiness(self) -> ChatReadiness:
        return ChatReadiness(False, False, 5)

    async def answer(self, question: str) -> ChatAnswer:
        raise AssertionError("greetings must bypass knowledge lookup")

    def stream(self, question: str) -> AsyncIterator[ChatEvent]:
        raise AssertionError("greeting streams must bypass knowledge lookup")


class RecordingProvider(FailIfCalledProvider):
    """Provider that records delegated questions and returns a fixed answer."""

    def __init__(self) -> None:
        self.questions: list[str] = []

    async def answer(self, question: str) -> ChatAnswer:
        self.questions.append(question)
        return ChatAnswer(text=f"delegated: {question}")

    def stream(self, question: str) -> AsyncIterator[ChatEvent]:
        self.questions.append(question)

        async def events() -> AsyncIterator[ChatEvent]:
            yield ChatEvent(event="delta", text=f"delegated: {question}")
            yield ChatEvent(event="done")

        return events()


@pytest.mark.parametrize(
    "question", ["Hi", " HELLO! ", "Good morning", "Good evening?"]
)
def test_greetings_return_friendly_response_without_provider(question: str) -> None:
    service = GreetingFirstChatService(FailIfCalledProvider())

    answer = asyncio.run(service.answer(question))

    assert "Clockwrk assistant" in answer.text
    assert answer.sources == ()
    assert answer.refused is False


def test_greeting_stream_emits_deltas_followed_by_done() -> None:
    service = GreetingFirstChatService(FailIfCalledProvider())

    async def collect_events() -> list[ChatEvent]:
        return [event async for event in service.stream("Hello")]

    events = asyncio.run(collect_events())

    assert events[-1].event == "done"
    assert all(event.event == "delta" for event in events[:-1])
    assert "".join(event.text or "" for event in events[:-1]).startswith("Hi there!")


def test_mixed_greeting_and_question_is_delegated_unchanged() -> None:
    provider = RecordingProvider()
    service = GreetingFirstChatService(provider)
    question = "Hi, tell me about pricing"

    answer = asyncio.run(service.answer(question))

    assert answer.text == f"delegated: {question}"
    assert provider.questions == [question]


def test_non_greeting_stream_is_delegated_unchanged() -> None:
    provider = RecordingProvider()
    service = GreetingFirstChatService(provider)
    question = "What services do you offer?"

    async def collect_events() -> list[ChatEvent]:
        return [event async for event in service.stream(question)]

    events = asyncio.run(collect_events())

    assert [event.event for event in events] == ["delta", "done"]
    assert events[0].text == f"delegated: {question}"
    assert provider.questions == [question]


def test_unavailable_provider_reports_degraded_readiness_and_raises() -> None:
    provider = UnavailableKnowledgeProvider(retrieval_top_k=7)
    service = GreetingFirstChatService(provider)

    assert service.readiness == ChatReadiness(False, False, 7)
    with pytest.raises(KnowledgeUnavailableError):
        asyncio.run(service.answer("What services do you offer?"))


def test_unavailable_provider_rejects_stream_synchronously() -> None:
    service = GreetingFirstChatService(UnavailableKnowledgeProvider(retrieval_top_k=5))

    with pytest.raises(KnowledgeUnavailableError):
        service.stream("What services do you offer?")
