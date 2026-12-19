"""FastAPI application factory and local development app."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.chat_service import (
    ChatService,
    GreetingFirstChatService,
    UnavailableKnowledgeProvider,
)
from app.config import Settings
from app.routes import router
from content.chroma_store import VectorStore
from content.embeddings import Embedder
from content.llm import LLMProvider
from content.rag import RAGService
from content.retrieval import Retriever

LOCAL_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"


def create_rag_chat_service(
    settings: Settings,
    retriever: Retriever,
    llm: LLMProvider,
) -> ChatService:
    """Compose the greeting layer and an injected evidence-grounded RAG service.

    Args:
        settings: Validated RAG and provider configuration.
        retriever: A vector or test retriever implementing the retrieval protocol.
        llm: A configured async LLM provider implementation.

    Returns:
        A chat service accepted by :func:`create_app`.
    """
    return GreetingFirstChatService(RAGService(retriever, llm, settings))


def create_app(
    settings: Settings | None = None,
    chat_service: ChatService | None = None,
) -> FastAPI:
    """Create a FastAPI app with injectable settings and chat-service boundary.

    Args:
        settings: Optional settings instance for local runs or tests.
        chat_service: Optional implementation of the application chat protocol.

    Returns:
        A configured FastAPI application.
    """
    resolved_settings = settings if settings is not None else Settings()
    service = (
        chat_service
        if chat_service is not None
        else GreetingFirstChatService(
            UnavailableKnowledgeProvider(resolved_settings.retrieval_top_k)
        )
    )
    application = FastAPI(title="Clockwrk Chatbot")
    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_origin_regex=LOCAL_ORIGIN_REGEX,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["accept", "content-type"],
    )
    application.state.settings = resolved_settings
    application.state.chat_service = service
    application.state.static_dir = Path(__file__).parent / "static"
    application.include_router(router)
    return application


def create_local_app(
    settings: Settings | None = None,
    *,
    store: VectorStore | None = None,
    embedder: Embedder | None = None,
    llm: LLMProvider | None = None,
) -> FastAPI:
    """Create the local Chroma-backed app when configured dependencies exist.

    Model weights are loaded lazily on first embedding call. An absent key, absent
    Chroma extra, or unusable local collection leaves greetings and health available.
    """
    resolved = settings if settings is not None else Settings()
    if resolved.llm_api_key is None:
        return create_app(resolved)

    import importlib.util
    import logging

    logger = logging.getLogger(__name__)
    if store is None and importlib.util.find_spec("chromadb") is None:
        return create_app(resolved)

    active_llm = llm
    try:
        if store is None:
            from content.chroma_store import ChromaVectorStore

            store = ChromaVectorStore(resolved)
        active_embedder = embedder if embedder is not None else Embedder()
        if active_llm is None:
            from content.llm import OpenAICompatibleProvider

            active_llm = OpenAICompatibleProvider(resolved)
        from content.runtime import build_indexed_chat_service

        service = build_indexed_chat_service(
            resolved,
            store=store,
            embedder=active_embedder,
            llm=active_llm,
        )
    except Exception:
        logger.warning(
            "Local Clockwrk index initialization failed; using degraded mode."
        )
        return create_app(resolved)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            close = getattr(active_llm, "close", None)
            if callable(close):
                await close()

    application = create_app(resolved, service)
    application.router.lifespan_context = lifespan
    return application


app = create_local_app()
