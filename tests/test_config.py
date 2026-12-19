import pytest
from pydantic import ValidationError

from app.config import Settings


def test_settings_default_to_closed_extra_origin_list() -> None:
    settings = Settings(_env_file=None)

    assert settings.cors_origins == []
    assert settings.retrieval_top_k == 5


def test_settings_accepts_explicit_https_origin() -> None:
    settings = Settings(cors_origins=["https://chat.example.test"])

    assert settings.cors_origins == ["https://chat.example.test"]


def test_settings_normalizes_trailing_origin_slash() -> None:
    settings = Settings(cors_origins=["https://chat.example.test/"])

    assert settings.cors_origins == ["https://chat.example.test"]


@pytest.mark.parametrize(
    "origin",
    [
        "*",
        "file://example.test",
        "https://user:password@example.test",
        "https://example.test/path",
        "https://example.test/?query=1",
        "https://example.test/#fragment",
        "https://example.test:65536",
        "https://example.test:invalid",
    ],
)
def test_settings_rejects_unsafe_origin(origin: str) -> None:
    with pytest.raises(ValidationError):
        Settings(cors_origins=[origin])


@pytest.mark.parametrize("retrieval_top_k", [0, 21])
def test_settings_rejects_out_of_range_top_k(retrieval_top_k: int) -> None:
    with pytest.raises(ValidationError):
        Settings(retrieval_top_k=retrieval_top_k)


def test_settings_loads_environment_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CORS_ORIGINS", '["https://chat.example.test"]')
    monkeypatch.setenv("RETRIEVAL_TOP_K", "8")

    settings = Settings()

    assert settings.cors_origins == ["https://chat.example.test"]
    assert settings.retrieval_top_k == 8


def test_settings_defaults_to_gemini_free_model_and_embedding() -> None:
    settings = Settings(_env_file=None)

    assert (
        settings.llm_base_url
        == "https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    assert settings.llm_model == "gemini-3.5-flash-lite"
    assert settings.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.retrieval_relevance_threshold == 0.55
    assert settings.retrieval_max_context_chars == 12000


def test_settings_accepts_gemini_environment_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    monkeypatch.setenv("LLM_MODEL", "gemini-test-model")
    monkeypatch.setenv("RETRIEVAL_RELEVANCE_THRESHOLD", "0.72")
    monkeypatch.setenv("RETRIEVAL_MAX_CONTEXT_CHARS", "8000")
    monkeypatch.setenv("EMBEDDING_MODEL", "test-embedding-model")

    settings = Settings()

    assert settings.llm_api_key is not None
    assert settings.llm_api_key.get_secret_value() == "not-a-real-key"
    assert settings.llm_model == "gemini-test-model"
    assert settings.retrieval_relevance_threshold == 0.72
    assert settings.retrieval_max_context_chars == 8000
    assert settings.embedding_model == "test-embedding-model"
    assert "not-a-real-key" not in repr(settings)


@pytest.mark.parametrize("threshold", [-0.01, 1.01])
def test_settings_rejects_invalid_relevance_threshold(threshold: float) -> None:
    with pytest.raises(ValidationError):
        Settings(retrieval_relevance_threshold=threshold)


@pytest.mark.parametrize("limit", [0, -1])
def test_settings_rejects_invalid_context_limit(limit: int) -> None:
    with pytest.raises(ValidationError):
        Settings(retrieval_max_context_chars=limit)
