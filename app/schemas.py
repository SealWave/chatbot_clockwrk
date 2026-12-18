"""Validated request and response models for the HTTP API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.source_urls import is_trusted_source_url


class ChatRequest(BaseModel):
    """A single visitor question; conversation history is not accepted."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)

    @field_validator("question")
    @classmethod
    def strip_and_check_question(cls, value: str) -> str:
        question = value.strip()
        if not question:
            raise ValueError("Question must not be blank.")
        return question


class SourceRef(BaseModel):
    """Validated source metadata exposed alongside an answer."""

    model_config = ConfigDict(extra="forbid")

    url: str
    page_title: str
    section_heading: str

    @field_validator("url")
    @classmethod
    def require_clockwrk_https_url(cls, value: str) -> str:
        if not is_trusted_source_url(value):
            raise ValueError("Source URLs must be HTTPS links on clockwrk.io.")
        return value


class ChatResponse(BaseModel):
    """A grounded answer, citation list, and refusal indicator."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    sources: list[SourceRef]
    refused: bool


class HealthResponse(BaseModel):
    """Secret-safe readiness information for local health checks."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    provider_configured: bool
    index_ready: bool
    retrieval_top_k: int


class ChatEvent(BaseModel):
    """SSE event payload for one streaming response."""

    model_config = ConfigDict(extra="forbid")

    event: Literal["delta", "sources", "done", "error"]
    text: str | None = None
    sources: list[SourceRef] | None = None
    message: str | None = None
