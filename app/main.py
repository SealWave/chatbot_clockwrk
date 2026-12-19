"""FastAPI application factory and local development app."""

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


app = create_app()
