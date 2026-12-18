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
