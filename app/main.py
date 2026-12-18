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

LOCAL_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"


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
