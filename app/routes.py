"""HTTP endpoints for readiness, grounded chat, SSE streaming, and static demo files."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse

from app.llm import (
    LLMProviderError,
    LLMProviderTimeoutError,
)
from app.rag import ProviderNotConfiguredError
from app.schemas import ChatEvent, ChatRequest, ChatResponse, HealthResponse
from app.vector_store import IndexNotReadyError

router = APIRouter()


@router.get("/api/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Return secret-safe provider and index readiness."""
    settings = request.app.state.settings
    index_ready = _index_is_ready(request)
    return HealthResponse(
        status="ok" if settings.provider_configured and index_ready else "degraded",
        provider_configured=settings.provider_configured,
        index_ready=index_ready,
        retrieval_top_k=settings.retrieval_top_k,
    )


@router.post("/api/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, request: Request) -> ChatResponse:
    """Return one grounded answer and source links."""
    if not _index_is_ready(request):
        raise HTTPException(status_code=503, detail="The Clockwrk index is not ready.")
    rag_service = request.app.state.rag_service
    try:
        answer = await rag_service.answer(body.question)
    except ProviderNotConfiguredError as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "The model provider is not configured. Set LLM_BASE_URL, "
                "LLM_API_KEY, and LLM_MODEL."
            ),
        ) from exc
    except IndexNotReadyError as exc:
        raise HTTPException(
            status_code=503, detail="The Clockwrk index is not ready."
        ) from exc
    except LLMProviderTimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail="The model provider timed out. Please try again.",
        ) from exc
    except LLMProviderError as exc:
        raise HTTPException(
            status_code=502,
            detail="The model provider could not complete the request.",
        ) from exc
    return ChatResponse(
        answer=answer.text,
        sources=list(answer.sources),
        refused=answer.refused,
    )


@router.post("/api/chat/stream")
async def chat_stream(body: ChatRequest, request: Request) -> StreamingResponse:
    """Stream grounded answer deltas and citations as Server-Sent Events."""
    if not _index_is_ready(request):
        raise HTTPException(status_code=503, detail="The Clockwrk index is not ready.")
    settings = request.app.state.settings
    rag_service = request.app.state.rag_service
    if (
        not settings.provider_configured
        or getattr(rag_service, "provider", None) is None
    ):
        raise HTTPException(
            status_code=503,
            detail=(
                "The model provider is not configured. Set LLM_BASE_URL, "
                "LLM_API_KEY, and LLM_MODEL."
            ),
        )

    async def event_stream() -> AsyncIterator[str]:
        try:
            async for event in rag_service.stream(body.question):
                yield _format_sse(event)
        except asyncio.CancelledError:
            raise
        except ProviderNotConfiguredError:
            yield _format_sse(
                ChatEvent(
                    event="error", message="The model provider is not configured."
                )
            )
        except IndexNotReadyError:
            yield _format_sse(
                ChatEvent(event="error", message="The Clockwrk index is not ready.")
            )
        except LLMProviderTimeoutError:
            yield _format_sse(
                ChatEvent(event="error", message="The model provider timed out.")
            )
        except LLMProviderError:
            yield _format_sse(
                ChatEvent(
                    event="error",
                    message="The model provider could not complete the request.",
                )
            )
        except Exception:
            yield _format_sse(
                ChatEvent(event="error", message="The response could not be completed.")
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
    """Serve the generated embeddable widget bundle."""
    return _static_file(request, "widget.js", "application/javascript")


@router.get("/demo.js", include_in_schema=False)
def demo_bundle(request: Request) -> FileResponse:
    """Serve the generated demo-page animation bundle."""
    return _static_file(request, "demo.js", "application/javascript")


@router.get("/demo", include_in_schema=False)
def demo_page(request: Request) -> FileResponse:
    """Serve the local demonstration page."""
    return _static_file(request, "demo.html", "text/html")


def _index_is_ready(request: Request) -> bool:
    try:
        return bool(request.app.state.vector_store.active_collection_name)
    except Exception:
        return False


def _format_sse(event: ChatEvent) -> str:
    return f"event: {event.event}\ndata: {event.model_dump_json(exclude_none=True)}\n\n"


def _static_file(request: Request, name: str, media_type: str) -> FileResponse:
    path = Path(request.app.state.static_dir) / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Static asset is not available.")
    return FileResponse(path, media_type=media_type)
