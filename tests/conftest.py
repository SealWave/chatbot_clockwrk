import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture
def local_settings() -> Settings:
    """Return settings with no environment-dependent extra CORS origins."""
    return Settings(cors_origins=[], retrieval_top_k=5)


@pytest.fixture
def local_client(local_settings: Settings) -> TestClient:
    """Create a client for the app with its unavailable default provider."""
    return TestClient(create_app(settings=local_settings))
