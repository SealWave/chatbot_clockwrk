"""Environment-backed configuration for the Clockwrk chatbot application."""

from urllib.parse import urlsplit

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


class Settings(BaseSettings):
    """Validated environment settings used by the HTTP and chat layers."""

    model_config = SettingsConfigDict(
        env_prefix="", extra="ignore", populate_by_name=True
    )

    cors_origins: list[str] = Field(default_factory=list)
    retrieval_top_k: int = Field(default=5, ge=1, le=20)
    retrieval_relevance_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    retrieval_max_context_chars: int = Field(default=12000, ge=100, le=100000)
    embedding_model: str = Field(default=DEFAULT_EMBEDDING_MODEL, min_length=1)
    llm_base_url: str = Field(default=DEFAULT_GEMINI_BASE_URL, min_length=1)
    llm_model: str = Field(default=DEFAULT_GEMINI_MODEL, min_length=1)
    llm_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GEMINI_API_KEY", "LLM_API_KEY"),
        repr=False,
    )
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)

    @field_validator("cors_origins")
    @classmethod
    def validate_cors_origins(cls, origins: list[str]) -> list[str]:
        """Accept only explicit HTTP(S) origins without credentials or paths."""
        normalized_origins: list[str] = []
        for origin in origins:
            if origin != origin.strip() or origin == "*":
                raise ValueError("CORS origins must be explicit HTTP(S) origins.")
            parsed = urlsplit(origin)
            try:
                port = parsed.port
            except ValueError as exc:
                raise ValueError("CORS origin contains an invalid port.") from exc
            if port is not None and not 1 <= port <= 65535:
                raise ValueError("CORS origin contains an invalid port.")
            if (
                parsed.scheme not in {"http", "https"}
                or parsed.hostname is None
                or parsed.username is not None
                or parsed.password is not None
                or parsed.path not in {"", "/"}
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError("CORS origins must be explicit HTTP(S) origins.")
            normalized_origins.append(origin.removesuffix("/"))
        return normalized_origins
