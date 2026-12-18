"""Environment-backed configuration for the Clockwrk chatbot application."""

from urllib.parse import urlsplit

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Validated environment settings used by the HTTP and chat layers."""

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")

    cors_origins: list[str] = Field(default_factory=list)
    retrieval_top_k: int = Field(default=5, ge=1, le=20)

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
