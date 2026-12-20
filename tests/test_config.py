from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings


def test_settings_default_to_closed_extra_origin_list() -> None:
    settings = Settings(_env_file=None)

    assert settings.cors_origins == []
    assert settings.retrieval_top_k == 5


def test_chunk_and_index_settings_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.chroma_persist_directory == Path("./data/chroma")
    assert settings.chroma_collection_name == "clockwrk_pages"
    assert settings.chunk_target_tokens == 180
    assert settings.chunk_overlap_tokens == 30
    assert settings.embedding_batch_size == 32
    assert settings.index_write_batch_size == 64


def test_overlap_must_be_smaller_than_target() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_target_tokens=30, chunk_overlap_tokens=30)


def test_blank_api_key_is_unconfigured() -> None:
    assert Settings(_env_file=None, llm_api_key="").llm_api_key is None
    assert Settings(_env_file=None, llm_api_key="  ").llm_api_key is None


def test_index_batch_sizes_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, embedding_batch_size=0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, index_write_batch_size=0)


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


def test_settings_loads_dotenv_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=dotenv-test-key\nLLM_MODEL=dotenv-test-model\n",
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)

    assert settings.llm_api_key is not None
    assert settings.llm_api_key.get_secret_value() == "dotenv-test-key"
    assert settings.llm_model == "dotenv-test-model"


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
