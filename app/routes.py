"""HTTP endpoints for health, chat, SSE streaming, and local static assets."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import ValidationError

from app.chat_service import (
    ChatAnswer,
    ChatProviderError,
    ChatProviderTimeoutError,
    ChatServiceError,
    ChatSource,
    KnowledgeUnavailableError,
)
from app.chat_service import ChatEvent as ServiceChatEvent
from app.schemas import ChatEvent as ChatEventSchema
from app.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    SourceRef,
)

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/api/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Return provider and index readiness without exposing configuration."""
    readiness = request.app.state.chat_service.readiness
    ready = readiness.provider_configured and readiness.index_ready
    return HealthResponse(
        status="ok" if ready else "degraded",
        provider_configured=readiness.provider_configured,
        index_ready=readiness.index_ready,
        retrieval_top_k=readiness.retrieval_top_k,
    )


@router.post("/api/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, request: Request) -> ChatResponse:
    """Return a validated chat answer and allowlisted source links."""
    try:
        answer = await request.app.state.chat_service.answer(body.question)
        return _to_chat_response(answer)
    except KnowledgeUnavailableError as exc:
        raise _http_error(exc) from exc
    except ChatProviderTimeoutError as exc:
        raise _http_error(exc) from exc
    except ChatProviderError as exc:
        raise _http_error(exc) from exc
    except ChatServiceError as exc:
        raise _http_error(exc) from exc
    except Exception as exc:
        logger.error("Unexpected failure during chat response.")
        raise HTTPException(
            status_code=502,
            detail="The model provider could not complete the request.",
        ) from exc


@router.post("/api/chat/stream")
async def chat_stream(body: ChatRequest, request: Request) -> StreamingResponse:
    """Stream response deltas, sources, and completion as Server-Sent Events."""
    try:
        events = request.app.state.chat_service.stream(body.question)
    except ChatServiceError as exc:
        raise _http_error(exc) from exc
    except Exception as exc:
        logger.error("Unexpected failure while starting streamed chat response.")
        raise HTTPException(
            status_code=502,
            detail="The model provider could not complete the request.",
        ) from exc

    async def event_stream() -> AsyncIterator[str]:
        try:
            async for event in events:
                yield _format_sse(_to_event_schema(event))
        except asyncio.CancelledError:
            raise
        except ChatServiceError as exc:
            yield _format_sse(_safe_error_event(exc))
        except Exception:
            logger.error("Unexpected failure during streamed chat response.")
            yield _format_sse(
                ChatEventSchema(
                    event="error", message="The response could not be completed."
                )
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/widget.js", include_in_schema=False)
def widget_bundle(request: Request) -> FileResponse:
    """Serve the vanilla JavaScript embed entry point."""
    return _static_file(request, "widget.js", "application/javascript")


@router.get("/demo", include_in_schema=False)
def demo_page(request: Request) -> FileResponse:
    """Serve the local gray demo page."""
    return _static_file(request, "demo.html", "text/html")


def _http_error(error: ChatServiceError) -> HTTPException:
    """Translate service exceptions to safe HTTP response messages."""
    if isinstance(error, KnowledgeUnavailableError):
        return HTTPException(
            status_code=503,
            detail="The Clockwrk knowledge service is not configured.",
        )
    if isinstance(error, ChatProviderTimeoutError):
        return HTTPException(
            status_code=504,
            detail="The model provider timed out. Please try again.",
        )
    return HTTPException(
        status_code=502,
        detail="The model provider could not complete the request.",
    )


def _to_chat_response(answer: ChatAnswer) -> ChatResponse:
    """Convert a domain answer into the validated public response model."""
    try:
        return ChatResponse(
            answer=answer.text,
            sources=[_to_source_ref(source) for source in answer.sources],
            refused=answer.refused,
        )
    except ValidationError as exc:
        raise ChatProviderError("Provider returned invalid answer metadata.") from exc


def _to_event_schema(event: ServiceChatEvent) -> ChatEventSchema:
    """Convert a service event into a safe public SSE payload."""
    if event.event == "error":
        return _safe_error_event(ChatProviderError("Provider emitted an error."))
    try:
        sources = (
            [_to_source_ref(source) for source in event.sources]
            if event.sources is not None
            else None
        )
        return ChatEventSchema(
            event=event.event,
            text=event.text,
            sources=sources,
            message=None,
        )
    except ValidationError as exc:
        raise ChatProviderError("Provider returned invalid source metadata.") from exc


def _to_source_ref(source: ChatSource) -> SourceRef:
    """Validate one domain source before exposing it to the browser."""
    try:
        return SourceRef(
            url=source.url,
            page_title=source.page_title,
            section_heading=source.section_heading,
        )
    except ValidationError as exc:
        raise ChatProviderError("Provider returned an untrusted source URL.") from exc


def _safe_error_event(error: ChatServiceError) -> ChatEventSchema:
    """Create an error event without leaking provider exception details."""
    if isinstance(error, KnowledgeUnavailableError):
        message = "The Clockwrk knowledge service is not configured."
    elif isinstance(error, ChatProviderTimeoutError):
        message = "The model provider timed out. Please try again."
    else:
        message = "The model provider could not complete the request."
    return ChatEventSchema(
        event="error",
        message=message,
    )


def _format_sse(event: ChatEventSchema) -> str:
    """Serialize one validated event using the SSE wire format."""
    return f"event: {event.event}\ndata: {event.model_dump_json(exclude_none=True)}\n\n"


def _static_file(request: Request, name: str, media_type: str) -> FileResponse:
    """Serve a named asset only when it exists beneath the static directory."""
    static_root = Path(request.app.state.static_dir).resolve()
    path = (static_root / name).resolve()
    if path.parent != static_root or not path.is_file():
        raise HTTPException(status_code=404, detail="Static asset is not available.")
    return FileResponse(
        path,
        media_type=media_type,
        headers={"Cache-Control": "no-cache"},
    )
