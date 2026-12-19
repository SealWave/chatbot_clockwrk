from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import cast

import pytest
from fastapi.testclient import TestClient

from app.chat_service import (
    ChatAnswer,
    ChatProviderError,
    ChatProviderTimeoutError,
    ChatReadiness,
    ChatServiceError,
    ChatSource,
    KnowledgeUnavailableError,
)
from app.chat_service import ChatEvent as ServiceEvent
from app.config import Settings
from app.main import create_app, create_rag_chat_service
from content.llm import Message
from content.models import Chunk
from content.retrieval import RetrievedChunk

SOURCE = ChatSource(
    url="https://clockwrk.io/services#pricing",
    page_title="Clockwrk Services",
    section_heading="Pricing",
)


class FakeChatService:
    """Test service that exposes deterministic answers and SSE events."""

    def __init__(self, readiness: ChatReadiness | None = None) -> None:
        self._readiness = readiness or ChatReadiness(True, True, 5)
        self.questions: list[str] = []

    @property
    def readiness(self) -> ChatReadiness:
        return self._readiness

    async def answer(self, question: str) -> ChatAnswer:
        self.questions.append(question)
        return ChatAnswer(
            text=f"Answer for: {question}",
            sources=(SOURCE,),
            refused=False,
        )

    def stream(self, question: str) -> AsyncIterator[ServiceEvent]:
        self.questions.append(question)

        async def events() -> AsyncIterator[ServiceEvent]:
            yield ServiceEvent(event="delta", text="A streamed ")
            yield ServiceEvent(event="delta", text="answer.")
            yield ServiceEvent(event="sources", sources=(SOURCE,))
            yield ServiceEvent(event="done")

        return events()


class UnavailableChatService(FakeChatService):
    """Service that includes an internal marker to check error sanitizing."""

    async def answer(self, question: str) -> ChatAnswer:
        raise KnowledgeUnavailableError("private provider detail: test-token")

    def stream(self, question: str) -> AsyncIterator[ServiceEvent]:
        raise KnowledgeUnavailableError("private provider detail: test-token")


class TimeoutChatService(FakeChatService):
    """Service used to verify timeout status translation."""

    async def answer(self, question: str) -> ChatAnswer:
        raise ChatProviderTimeoutError("private timeout detail")


class FailedChatService(FakeChatService):
    """Service used to verify provider failure status translation."""

    async def answer(self, question: str) -> ChatAnswer:
        raise ChatProviderError("private provider detail")


class UnexpectedChatService(FakeChatService):
    """Service used to verify unexpected errors stay generic to clients."""

    async def answer(self, question: str) -> ChatAnswer:
        raise ChatServiceError("private exception detail")


class RuntimeFailureChatService(FakeChatService):
    """Service that raises an unexpected error before returning a response."""

    async def answer(self, question: str) -> ChatAnswer:
        raise RuntimeError("private implementation detail")


class RuntimeFailureStreamChatService(FakeChatService):
    """Service that fails synchronously while creating its event stream."""

    def stream(self, question: str) -> AsyncIterator[ServiceEvent]:
        raise RuntimeError("private stream setup detail")


class InvalidSourceChatService(FakeChatService):
    """Service that returns a source outside the public allowlist."""

    async def answer(self, question: str) -> ChatAnswer:
        return ChatAnswer(
            text="Unsafe source",
            sources=(ChatSource("https://evil.example/private", "Private", "Private"),),
        )


class FailedStreamChatService(FakeChatService):
    """Service whose asynchronous stream fails after sending one delta."""

    def stream(self, question: str) -> AsyncIterator[ServiceEvent]:
        async def events() -> AsyncIterator[ServiceEvent]:
            yield ServiceEvent(event="delta", text="Partial answer")
            raise ChatProviderError("private stream detail")

        return events()


class TimeoutStreamChatService(FakeChatService):
    """Service whose asynchronous stream times out after one delta."""

    def stream(self, question: str) -> AsyncIterator[ServiceEvent]:
        async def events() -> AsyncIterator[ServiceEvent]:
            yield ServiceEvent(event="delta", text="Partial answer")
            raise ChatProviderTimeoutError("private timeout detail")

        return events()


class ErrorEventChatService(FakeChatService):
    """Service that tries to include private detail in an error event."""

    def stream(self, question: str) -> AsyncIterator[ServiceEvent]:
        async def events() -> AsyncIterator[ServiceEvent]:
            yield ServiceEvent(event="error", message="private event detail")

        return events()


class InvalidAnswerChatService(FakeChatService):
    """Service that returns malformed answer data to test response validation."""

    async def answer(self, question: str) -> ChatAnswer:
        return ChatAnswer(text=cast(str, 1))


class UnexpectedStreamChatService(FakeChatService):
    """Service whose stream fails with an unexpected implementation error."""

    def stream(self, question: str) -> AsyncIterator[ServiceEvent]:
        async def events() -> AsyncIterator[ServiceEvent]:
            yield ServiceEvent(event="delta", text="Partial answer")
            raise RuntimeError("private unexpected detail")

        return events()


def make_client(service: object) -> TestClient:
    """Create a test client with deterministic local-only settings."""
    settings = Settings(cors_origins=[], retrieval_top_k=5)
    return TestClient(
        create_app(settings=settings, chat_service=service),
        raise_server_exceptions=False,
    )


def test_health_reports_degraded_without_provider(local_client: TestClient) -> None:
    response = local_client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "degraded",
        "provider_configured": False,
        "index_ready": False,
        "retrieval_top_k": 5,
    }


def test_health_reports_ready_service() -> None:
    client = make_client(FakeChatService())

    response = client.get("/api/health")

    assert response.json()["status"] == "ok"
    assert response.json()["provider_configured"] is True
    assert response.json()["index_ready"] is True


def test_health_is_degraded_when_either_component_is_unready() -> None:
    client = make_client(FakeChatService(ChatReadiness(True, False, 3)))

    response = client.get("/api/health")

    assert response.json()["status"] == "degraded"
    assert response.json()["retrieval_top_k"] == 3


def test_greeting_works_without_knowledge_provider(local_client: TestClient) -> None:
    response = local_client.post("/api/chat", json={"question": "Good morning"})

    assert response.status_code == 200
    assert "Clockwrk assistant" in response.json()["answer"]
    assert response.json()["sources"] == []


def test_chat_maps_answer_and_sources() -> None:
    service = FakeChatService()
    response = make_client(service).post(
        "/api/chat", json={"question": "What does Clockwrk offer?"}
    )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Answer for: What does Clockwrk offer?",
        "sources": [
            {
                "url": SOURCE.url,
                "page_title": SOURCE.page_title,
                "section_heading": SOURCE.section_heading,
            }
        ],
        "refused": False,
    }
    assert service.questions == ["What does Clockwrk offer?"]


def test_unavailable_knowledge_returns_safe_503() -> None:
    response = make_client(UnavailableChatService()).post(
        "/api/chat", json={"question": "What services do you offer?"}
    )

    assert response.status_code == 503
    assert (
        response.json()["detail"] == "The Clockwrk knowledge service is not configured."
    )
    assert "test-token" not in response.text


def test_provider_timeout_returns_safe_504() -> None:
    response = make_client(TimeoutChatService()).post(
        "/api/chat", json={"question": "What services do you offer?"}
    )

    assert response.status_code == 504
    assert (
        response.json()["detail"] == "The model provider timed out. Please try again."
    )


def test_provider_failure_returns_safe_502() -> None:
    response = make_client(FailedChatService()).post(
        "/api/chat", json={"question": "What services do you offer?"}
    )

    assert response.status_code == 502
    assert (
        response.json()["detail"]
        == "The model provider could not complete the request."
    )


def test_untrusted_source_returns_safe_502() -> None:
    response = make_client(InvalidSourceChatService()).post(
        "/api/chat", json={"question": "Where is the private source?"}
    )

    assert response.status_code == 502
    assert (
        response.json()["detail"]
        == "The model provider could not complete the request."
    )


def test_unexpected_chat_error_does_not_expose_details() -> None:
    response = make_client(UnexpectedChatService()).post(
        "/api/chat", json={"question": "What services do you offer?"}
    )

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "The model provider could not complete the request."
    )
    assert "private exception detail" not in response.text


def test_unexpected_chat_failure_is_sanitized() -> None:
    response = make_client(RuntimeFailureChatService()).post(
        "/api/chat", json={"question": "What does Clockwrk offer?"}
    )

    assert response.status_code == 502
    assert response.json() == {
        "detail": "The model provider could not complete the request."
    }
    assert "private implementation detail" not in response.text


def test_unexpected_stream_setup_failure_is_sanitized() -> None:
    response = make_client(RuntimeFailureStreamChatService()).post(
        "/api/chat/stream", json={"question": "What does Clockwrk offer?"}
    )

    assert response.status_code == 502
    assert response.json() == {
        "detail": "The model provider could not complete the request."
    }
    assert "private stream setup detail" not in response.text


def test_malformed_answer_returns_safe_502() -> None:
    response = make_client(InvalidAnswerChatService()).post(
        "/api/chat", json={"question": "Question with malformed answer"}
    )

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "The model provider could not complete the request."
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "   "},
        {"question": "x" * 2001},
        {"question": "hello", "unexpected": True},
    ],
)
def test_invalid_chat_payload_returns_422(
    local_client: TestClient, payload: dict[str, object]
) -> None:
    response = local_client.post("/api/chat", json=payload)

    assert response.status_code == 422


def test_stream_returns_progressive_events_and_sources() -> None:
    service = FakeChatService()
    response = make_client(service).post(
        "/api/chat/stream", json={"question": "Tell me about pricing"}
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "event: delta" in response.text
    assert "event: sources" in response.text
    assert "event: done" in response.text
    assert response.text.index('"text":"A streamed "') < response.text.index(
        '"text":"answer."'
    )
    assert service.questions == ["Tell me about pricing"]


def test_streaming_greeting_works_without_knowledge_provider(
    local_client: TestClient,
) -> None:
    response = local_client.post("/api/chat/stream", json={"question": "Hello"})

    assert response.status_code == 200
    assert "event: delta" in response.text
    assert "Clockwrk assistant" in response.text
    assert "event: done" in response.text


def test_unavailable_stream_fails_before_sse_starts() -> None:
    response = make_client(UnavailableChatService()).post(
        "/api/chat/stream", json={"question": "What services do you offer?"}
    )

    assert response.status_code == 503
    assert (
        response.json()["detail"] == "The Clockwrk knowledge service is not configured."
    )
    assert "test-token" not in response.text


def test_stream_failure_after_first_delta_becomes_safe_sse_error() -> None:
    response = make_client(FailedStreamChatService()).post(
        "/api/chat/stream", json={"question": "Stream a response"}
    )

    assert response.status_code == 200
    assert "Partial answer" in response.text
    assert "event: error" in response.text
    assert "The model provider could not complete the request." in response.text
    assert "private stream detail" not in response.text


def test_local_cors_preflight_is_explicitly_allowed() -> None:
    response = make_client(FakeChatService()).options(
        "/api/chat",
        headers={
            "Origin": "http://localhost:5500",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert response.headers["access-control-allow-origin"] == "http://localhost:5500"
    assert "access-control-allow-credentials" not in response.headers


def test_configured_exact_origin_is_allowed_without_credentials() -> None:
    settings = Settings(cors_origins=["https://chat.example.test"], retrieval_top_k=5)
    response = TestClient(
        create_app(settings=settings, chat_service=FakeChatService())
    ).options(
        "/api/chat",
        headers={
            "Origin": "https://chat.example.test",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert (
        response.headers["access-control-allow-origin"] == "https://chat.example.test"
    )
    assert "access-control-allow-credentials" not in response.headers


def test_unrelated_origin_does_not_receive_cors_permission() -> None:
    response = make_client(FakeChatService()).options(
        "/api/chat",
        headers={
            "Origin": "https://unrelated.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert "access-control-allow-origin" not in response.headers


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://clockwrk.io", True),
        ("https://clockwrk.io/services#pricing", True),
        ("http://clockwrk.io", False),
        ("https://clockwrk.example/services", False),
        ("https://user@clockwrk.io", False),
        ("https://clockwrk.io:invalid", False),
        ("https://clockwrk.io/services?next=/", False),
        ("https://clockwrk.io/private", False),
    ],
)
def test_source_urls_follow_clockwrk_allowlist(url: str, expected: bool) -> None:
    from app.source_urls import is_trusted_source_url

    assert is_trusted_source_url(url) is expected


def test_widget_route_serves_only_files_inside_static_directory(
    tmp_path: Path,
) -> None:
    (tmp_path / "widget.js").write_text(
        "globalThis.widgetLoaded = true;", encoding="utf-8"
    )
    client = make_client(FakeChatService())
    client.app.state.static_dir = tmp_path

    response = client.get("/widget.js")

    assert response.status_code == 200
    assert "widgetLoaded" in response.text


def test_demo_route_serves_file_from_static_directory(tmp_path: Path) -> None:
    (tmp_path / "demo.html").write_text("website here", encoding="utf-8")
    client = make_client(FakeChatService())
    client.app.state.static_dir = tmp_path

    response = client.get("/demo")

    assert response.status_code == 200
    assert response.text == "website here"


def test_stream_timeout_is_safe_after_response_starts() -> None:
    response = make_client(TimeoutStreamChatService()).post(
        "/api/chat/stream", json={"question": "Slow stream"}
    )

    assert response.status_code == 200
    assert "event: error" in response.text
    assert "The model provider timed out. Please try again." in response.text
    assert "private timeout detail" not in response.text


def test_service_error_event_detail_is_sanitized() -> None:
    response = make_client(ErrorEventChatService()).post(
        "/api/chat/stream", json={"question": "Stream error event"}
    )

    assert response.status_code == 200
    assert "event: error" in response.text
    assert "The model provider could not complete the request." in response.text
    assert "private event detail" not in response.text


def test_unexpected_stream_error_becomes_generic_sse_error() -> None:
    response = make_client(UnexpectedStreamChatService()).post(
        "/api/chat/stream", json={"question": "Unexpected stream failure"}
    )

    assert response.status_code == 200
    assert "event: error" in response.text
    assert "The response could not be completed." in response.text
    assert "private unexpected detail" not in response.text


def test_unavailable_widget_asset_returns_safe_404(tmp_path: Path) -> None:
    client = make_client(FakeChatService())
    client.app.state.static_dir = tmp_path
    response = client.get("/widget.js")

    assert response.status_code == 404
    assert response.json() == {"detail": "Static asset is not available."}


class APIRetriever:
    ready = True

    async def retrieve(self, question: str, *, top_k: int) -> list[RetrievedChunk]:
        del question, top_k
        return [
            RetrievedChunk(
                Chunk(
                    chunk_id="api-pricing",
                    text="The example package is $50 monthly.",
                    source_url="https://clockwrk.io/services#pricing",
                    page_title="Services",
                    section_heading="Pricing",
                    chunk_index=0,
                ),
                relevance=0.91,
            )
        ]


class APILLM:
    async def complete(self, messages: Sequence[Message]) -> str:
        return "The website lists the example package at $50 monthly."

    def stream(self, messages: Sequence[Message]) -> AsyncIterator[str]:
        async def events() -> AsyncIterator[str]:
            yield "The website lists $50 monthly."

        return events()


def make_rag_client() -> TestClient:
    settings = Settings(_env_file=None, retrieval_top_k=3)
    service = create_rag_chat_service(settings, APIRetriever(), APILLM())
    return TestClient(create_app(settings=settings, chat_service=service))


def test_api_accepts_composed_rag_service_and_returns_evidence_source() -> None:
    response = make_rag_client().post(
        "/api/chat", json={"question": "What is the monthly price?"}
    )

    assert response.status_code == 200
    assert response.json()["answer"] == (
        "The website lists the example package at $50 monthly."
    )
    assert response.json()["sources"] == [
        {
            "url": "https://clockwrk.io/services#pricing",
            "page_title": "Services",
            "section_heading": "Pricing",
        }
    ]


def test_api_rag_stream_emits_sources_before_done() -> None:
    response = make_rag_client().post(
        "/api/chat/stream", json={"question": "What is the monthly price?"}
    )

    assert response.status_code == 200
    assert response.text.index("event: delta") < response.text.index("event: sources")
    assert response.text.index("event: sources") < response.text.index("event: done")
    assert "https://clockwrk.io/services#pricing" in response.text
