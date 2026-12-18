# Clockwrk Chatbot Application Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complete the Clockwrk chatbot application layer with an injectable FastAPI chat service, greetings that bypass knowledge search, a shared embeddable chat widget, a gray local demo host, tests, and setup documentation.

**Architecture:** FastAPI routes adapt HTTP and SSE to a small `ChatService` protocol. `GreetingFirstChatService` handles greetings before delegating other questions to a replaceable `KnowledgeProvider`; the default provider reports that knowledge search is unavailable. A single vanilla JavaScript entry script creates a Shadow DOM widget and serves both the local demo and external embed installs.

**Tech Stack:** Python 3.11+, FastAPI, Pydantic v2, pydantic-settings, pytest, pytest-cov, httpx2, Playwright, vanilla JavaScript (ES2023), Node.js, Jest, jsdom, ESLint.

## Global Constraints

- Default CORS to explicit local development origins only, with no wildcard and no credentials.
- The service recognizes greetings such as “Hi”, “Hello”, and “Good morning” before calling any knowledge component.
- Until the RAG/LLM implementation is supplied, the default provider reports a clear unavailable error and health reports degraded readiness.
- Read the API base URL from the script tag's `data-api-url` attribute; when omitted, use the origin of the widget script URL.
- Use the existing request/response/event schemas and Clockwrk source URL allowlist where they fit the API contract.
- Use safe text insertion for generated content and URL validation before rendering source anchors.
- Render the local demo as a plain gray website with the visible text “website here”.
- Keep RAG retrieval/index implementation, chunking, embedding generation, LLM provider client, source corpus ingestion, and production credentials out of this scope.

---

## File map

- `pyproject.toml` — Python app dependencies, development dependencies, and pytest configuration.
- `.gitignore` — Ignore local virtual environments, Node dependencies, Python caches, and coverage output.
- `package.json` — JavaScript lint and widget test scripts plus development-only dependencies.
- `eslint.config.mjs` — Browser globals and ES2023 rules for the standalone widget script.
- `jest.config.mjs` — Jest configuration, widget coverage collection, and the 85% threshold.
- `app/config.py` — Environment-backed `Settings`, explicit origins, and safe local-origin CORS regex.
- `app/chat_service.py` — Service/domain types, readiness, greeting-first logic, provider protocol, and unavailable default provider.
- `app/main.py` — `create_app(settings, chat_service)` factory, middleware, app state, static directory, and default app.
- `app/routes.py` — Thin health, chat, stream, and static-file HTTP handlers; replace missing imports in the initial scaffold.
- `app/schemas.py` — Existing Pydantic models; preserve their extra-field rejection, question limits, and source URL validation.
- `app/static/widget.js` — Vanilla Shadow DOM chat widget, API configuration, SSE reader, accessible controls, and safe source rendering.
- `app/static/demo.html` — Gray “website here” host page loading the shared widget.
- `tests/test_config.py` — Environment and CORS settings validation.
- `tests/test_chat_service.py` — Greeting short-circuit, normal delegation, and unavailable provider behavior.
- `tests/test_api.py` — Health, chat, validation, CORS, SSE, and static route contracts.
- `tests/test_widget_browser.py` — Local FastAPI plus Playwright check of actual widget/API communication.
- `tests/widget.test.js` — jsdom tests for widget creation, API configuration, response rendering, and failure states.
- `tests/widget-installation.test.js` — widget discovery and fallback API URL tests.
- `README.md` — Install/run/test/demo/embed instructions and integration boundary.
- `AI-LOG.md` — Factual chronological record of requests, generated changes, user decisions, errors, and checks.

## Task 1: Add app configuration and development tooling

**Files:** Create `pyproject.toml`, `.gitignore`, `package.json`, `eslint.config.mjs`, `jest.config.mjs`, `app/config.py`, `tests/test_config.py`.

**Interfaces:** `Settings()` loads `CORS_ORIGINS` and `RETRIEVAL_TOP_K`; defaults have no extra origins and `retrieval_top_k=5`. Local CORS is enabled only by the exact regex `^https?://(localhost|127\.0\.0\.1)(:\d+)?$`.

- [x] **Step 1: Define dependencies and test commands.** Add a setuptools build backend to `pyproject.toml`; add FastAPI, Pydantic Settings, and Uvicorn as app dependencies; add pytest, pytest-cov, httpx2, Playwright, mypy, black, and ruff to the `dev` extra. Add Node scripts `test`, `test:coverage`, and `lint` using Jest, jsdom, and ESLint. Add Jest configuration with global line/statement/function coverage at least 85% and branch coverage at least 80%. Add `.gitignore` entries for `.venv/`, `node_modules/`, `.pytest_cache/`, `__pycache__/`, `.mypy_cache/`, `.ruff_cache/`, `.coverage`, and `coverage/`.

- [x] **Step 2: Write settings tests.** Assert defaults, valid explicit origins, rejection of `*`, rejection of non-HTTP schemes, and the positive `retrieval_top_k` constraint.

```python
import pytest
from pydantic import ValidationError

from app.config import Settings


def test_settings_default_to_closed_extra_origin_list() -> None:
    settings = Settings(_env_file=None)
    assert settings.cors_origins == []
    assert settings.retrieval_top_k == 5


def test_settings_accepts_explicit_http_origin() -> None:
    settings = Settings(cors_origins=["https://chat.example.test"])
    assert settings.cors_origins == ["https://chat.example.test"]


@pytest.mark.parametrize("origin", ["*", "file://example.test", "https://user:pass@example.test"])
def test_settings_rejects_unsafe_origin(origin: str) -> None:
    with pytest.raises(ValidationError):
        Settings(cors_origins=[origin])
```

- [x] **Step 3: Implement `Settings`.** Use `BaseSettings`, `SettingsConfigDict(env_prefix="", extra="ignore")`, `Field(ge=1, le=20)` for `retrieval_top_k`, and a field validator that rejects wildcard origins, non-HTTP(S), URL credentials, paths other than empty or `/`, queries, and fragments.

```python
from urllib.parse import urlsplit

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="", extra="ignore")

    cors_origins: list[str] = Field(default_factory=list)
    retrieval_top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("cors_origins")
    @classmethod
    def validate_cors_origins(cls, origins: list[str]) -> list[str]:
        for origin in origins:
            parsed = urlsplit(origin)
            if (
                origin == "*"
                or parsed.scheme not in {"http", "https"}
                or parsed.hostname is None
                or parsed.username is not None
                or parsed.password is not None
                or parsed.path not in {"", "/"}
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError("CORS origins must be explicit HTTP(S) origins.")
        return origins
```

- [x] **Step 4: Run the targeted tests and validators.** Run `python -m pytest tests/test_config.py -q`, `python -m black --check app/config.py tests/test_config.py`, `python -m ruff check app/config.py tests/test_config.py`, and `python -m mypy --strict app/config.py`. Expected: tests pass and each checker reports no issues.

- [x] **Step 5: Commit the settings/tooling task.** Commit `.gitignore`, `pyproject.toml`, `package.json`, `package-lock.json`, `eslint.config.mjs`, `jest.config.mjs`, `app/config.py`, and `tests/test_config.py` with message `build: add Clockwrk app configuration`.

## Task 2: Build the greeting-first chat-service boundary

**Files:** Create `app/chat_service.py`, `tests/test_chat_service.py`; update `AI-LOG.md`.

**Interfaces:** `ChatService.readiness -> ChatReadiness`; `ChatService.answer(question: str) -> ChatAnswer`; `ChatService.stream(question: str) -> AsyncIterator[ChatEvent]`. `KnowledgeProvider` exposes the same `answer` and `stream` operations plus readiness. `GreetingFirstChatService(provider)` implements `ChatService`.

- [x] **Step 1: Write failing service tests.** Use a `FailIfCalledProvider` whose `answer` and `stream` raise `AssertionError`; test normalized exact greetings (`"Hi"`, `" HELLO! "`, `"Good morning"`) return a friendly answer without provider calls. Test that `"Hi, what does Clockwrk do?"` is delegated. Test that stream greetings emit `delta` and `done`, and unavailable non-greeting calls raise `KnowledgeUnavailableError`.

```python
import asyncio
from collections.abc import AsyncIterator

import pytest

from app.chat_service import (
    ChatAnswer,
    ChatEvent,
    ChatReadiness,
    GreetingFirstChatService,
    KnowledgeUnavailableError,
)


class FailIfCalledProvider:
    readiness = ChatReadiness(False, False, 5)

    async def answer(self, question: str) -> ChatAnswer:
        raise AssertionError("greetings must bypass knowledge lookup")

    def stream(self, question: str) -> AsyncIterator[ChatEvent]:
        raise AssertionError("greeting streams must bypass knowledge lookup")


def test_greeting_is_answered_without_provider() -> None:
    service = GreetingFirstChatService(FailIfCalledProvider())
    answer = asyncio.run(service.answer(" Good morning! "))
    assert "Clockwrk assistant" in answer.text
    assert answer.sources == ()


def test_greeting_stream_emits_deltas_and_done() -> None:
    service = GreetingFirstChatService(FailIfCalledProvider())

    async def collect() -> list[ChatEvent]:
        return [event async for event in service.stream("Hello")]

    events = asyncio.run(collect())
    assert [event.event for event in events] == ["delta"] * (len(events) - 1) + ["done"]
    assert "".join(event.text or "" for event in events) != ""


def test_mixed_greeting_is_not_short_circuited() -> None:
    class RecordingProvider(FailIfCalledProvider):
        async def answer(self, question: str) -> ChatAnswer:
            return ChatAnswer(text=f"delegated: {question}")

    answer = asyncio.run(
        GreetingFirstChatService(RecordingProvider()).answer("Hi, tell me about pricing")
    )
    assert answer.text == "delegated: Hi, tell me about pricing"


def test_unavailable_provider_raises_domain_error() -> None:
    from app.chat_service import UnavailableKnowledgeProvider

    service = GreetingFirstChatService(UnavailableKnowledgeProvider(retrieval_top_k=5))
    with pytest.raises(KnowledgeUnavailableError):
        asyncio.run(service.answer("What services do you offer?"))
```

- [x] **Step 2: Add domain types and exceptions.** Define frozen, slotted dataclasses `ChatSource(url, page_title, section_heading)`, `ChatAnswer(text, sources=(), refused=False)`, `ChatEvent(event, text=None, sources=None, message=None)`, and `ChatReadiness(provider_configured, index_ready, retrieval_top_k)`. Restrict `ChatEvent.event` to `delta`, `sources`, `done`, or `error`. Define `KnowledgeUnavailableError`, `ChatProviderTimeoutError`, and `ChatProviderError`.

- [x] **Step 3: Implement the protocols and greeting service.** Normalize only surrounding whitespace, case, and terminal greeting punctuation; match complete phrases from `hi`, `hello`, `hey`, `good morning`, `good afternoon`, and `good evening`. Return a short Clockwrk welcome with no sources. For streams, split the greeting into ordered text deltas and finish with `done`. Delegate non-greetings unchanged to `KnowledgeProvider`.

- [x] **Step 4: Implement the default unavailable provider.** Its readiness is `ChatReadiness(False, False, configured_retrieval_top_k)`. `answer` and `stream` raise `KnowledgeUnavailableError` with a non-secret internal message; routes will map it to a safe public message.

The greeting service uses these exact decisions and event order:

```python
GREETING_TEXT = "Hi there! I'm the Clockwrk assistant. What would you like to know?"
GREETING_PHRASES = {"hi", "hello", "hey", "good morning", "good afternoon", "good evening"}


def _match_greeting(question: str) -> str | None:
    normalized = question.casefold().strip().strip(".,!?;:")
    return GREETING_TEXT if normalized in GREETING_PHRASES else None


class GreetingFirstChatService:
    def __init__(self, provider: KnowledgeProvider) -> None:
        self._provider = provider

    @property
    def readiness(self) -> ChatReadiness:
        return self._provider.readiness

    async def answer(self, question: str) -> ChatAnswer:
        greeting = _match_greeting(question)
        if greeting is not None:
            return ChatAnswer(text=greeting)
        return await self._provider.answer(question)

    def stream(self, question: str) -> AsyncIterator[ChatEvent]:
        greeting = _match_greeting(question)
        if greeting is None:
            return self._provider.stream(question)
        return self._stream_greeting(greeting)

    async def _stream_greeting(self, text: str) -> AsyncIterator[ChatEvent]:
        for offset in range(0, len(text), 18):
            yield ChatEvent(event="delta", text=text[offset : offset + 18])
        yield ChatEvent(event="done")
```

- [x] **Step 5: Run the service tests and Python checks.** Run `python -m pytest tests/test_chat_service.py -q`, `python -m black --check app/chat_service.py tests/test_chat_service.py`, `python -m ruff check app/chat_service.py tests/test_chat_service.py`, and `python -m mypy --strict app/chat_service.py`. Expected: tests pass and checkers report no issues. Public classes and methods have Google-style docstrings. Update `AI-LOG.md` with the service boundary and the exact tests run.

- [x] **Step 6: Commit the service task.** Commit `app/chat_service.py`, `tests/test_chat_service.py`, and `AI-LOG.md` with message `feat: add greeting-first chat service`.

## Task 3: Complete the FastAPI app and routes

**Files:** Create `app/main.py`; update `app/routes.py` while preserving its SSE formatting and safe static-file helper; create `tests/test_api.py` and shared test helpers in `tests/conftest.py`. Preserve `app/schemas.py` and `app/source_urls.py` as-is.

**Interfaces:** `create_app(settings: Settings | None = None, chat_service: ChatService | None = None) -> FastAPI`; default app is `app.main:app`. Store `settings`, `chat_service`, and `static_dir` in `app.state`.

- [x] **Step 1: Write failing route tests.** Inject a fake chat service and assert `/api/health` reports `ok` only when both readiness flags are true, `/api/chat` maps answers and sources to Pydantic responses, greeting requests return 200 with an unavailable provider, non-greeting requests return 503, and blank, over-2000-character, and extra-field requests return 422.

```python
import pytest
from fastapi.testclient import TestClient

from app.main import create_app


def test_greeting_works_while_knowledge_is_unavailable() -> None:
    client = TestClient(create_app())
    response = client.post("/api/chat", json={"question": "Hi"})
    assert response.status_code == 200
    assert "Clockwrk assistant" in response.json()["answer"]


def test_normal_question_returns_safe_503_until_provider_is_connected() -> None:
    client = TestClient(create_app())
    response = client.post("/api/chat", json={"question": "What services do you offer?"})
    assert response.status_code == 503
    assert response.json()["detail"] == "The Clockwrk knowledge service is not configured."


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "   "},
        {"question": "x" * 2001},
        {"question": "hello", "unexpected": True},
    ],
)
def test_invalid_chat_payload_returns_422(payload: dict[str, object]) -> None:
    response = TestClient(create_app()).post("/api/chat", json=payload)
    assert response.status_code == 422
```

- [x] **Step 2: Test and implement trusted sources.** Keep the existing `SourceRef` URL validator. Test accepted HTTPS Clockwrk home/services URLs and rejection of HTTP, other hosts, credentials, query strings, and unapproved paths. Map invalid upstream source metadata to a safe 502 instead of exposing a Pydantic traceback.

- [x] **Step 3: Add `create_app`.** Instantiate settings and the greeting-first default service when arguments are absent. Add `CORSMiddleware` with configured exact origins, the local regex, `allow_credentials=False`, explicit `GET`/`POST`/`OPTIONS` methods, and explicit content-type/accept headers. Include the router and attach only the app state needed by handlers.

```python
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.chat_service import ChatService, GreetingFirstChatService, UnavailableKnowledgeProvider
from app.config import Settings
from app.routes import router


LOCAL_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"


def create_app(
    settings: Settings | None = None,
    chat_service: ChatService | None = None,
) -> FastAPI:
    resolved_settings = settings or Settings()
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
```

- [x] **Step 4: Rewrite route handlers as HTTP adapters.** `/api/health` serializes the service readiness. `/api/chat` validates `ChatRequest`, awaits `ChatService.answer`, and maps unavailable knowledge to 503 with `The Clockwrk knowledge service is not configured.`, timeouts to 504 with `The model provider timed out. Please try again.`, and provider failures to 502 with `The model provider could not complete the request.` `/api/chat/stream` serializes `ChatEvent` values as SSE with `Cache-Control: no-cache`, `Connection: keep-alive`, and `X-Accel-Buffering: no`; preserve `asyncio.CancelledError` and map failures to an `error` event if streaming has started. Keep static responses constrained to files under `app/static`.

- [x] **Step 5: Run API tests.** Run `python -m pytest tests/test_api.py -q` and all tests from Tasks 1–2. Assert an allowed local `Origin` receives `access-control-allow-origin`, an unrelated origin does not, and SSE output contains ordered `delta`, `sources`, and `done` events for a fake stream. Expected: all targeted tests pass.

- [x] **Step 6: Run Python checks and commit.** Run black, ruff, and mypy on `app/main.py`, `app/routes.py`, and the modified tests. Commit the app, routes, schemas if changed, and API tests with message `feat: expose Clockwrk chat API`.

## Task 4: Create the Shadow DOM widget and gray demo host

**Files:** Create `app/static/widget.js`, `app/static/demo.html`, and `tests/widget.test.js`; update `package.json` only to correct the scripts or dependencies defined in Task 1.

**Interfaces:** Load with `<script src="http://localhost:8000/widget.js"></script>`. Optional `data-api-url="https://api.example.test"` sets the API base; absence uses `new URL(script.src).origin`. Widget controls use accessible names `Open Clockwrk chat`, `Close chat`, and `Send message`.

- [x] **Step 1: Write jsdom tests against the actual widget entry.** Load `widget.js` in a jsdom window with a mocked current script and `fetch`. Assert one Shadow DOM host is mounted, the configured base URL is used, opening the launcher shows the panel, a successful SSE response progressively fills the assistant message and source links, an HTTP failure displays a retryable error, and user text is inserted as text rather than interpreted as markup.

- [x] **Step 2: Add the demo host.** Create `app/static/demo.html` with a plain gray full-viewport body, the text `website here`, and the exact widget script source `/widget.js`; do not add navigation, cards, or marketing copy.

- [x] **Step 3: Emit the design preflight and build the widget shell.** Before writing widget UI code, print the requested `<design_plan>` block with the deterministic layout/font/motion simulation and verification checklist. Record that the page-level AIDA, hero, bento, and GSAP structures are omitted to preserve the user's explicit blank gray demo page. Then read `document.currentScript`, create a fixed host element, and attach an open Shadow Root. Inject widget-only CSS using a Geist-first system font stack, the black/white/lime palette, rounded panel, launcher, responsive panel dimensions, loading/error states, focus visibility, reduced-motion handling, and CSS transitions for open/close. Use DOM element creation and `textContent` for all conversation content; add JSDoc to the SSE parser and other complex functions.

- [x] **Step 4: Implement chat behavior.** Add welcome content, messages, input, submit and close controls, Enter-to-send behavior, disabled/loading state, accessible `aria-label`, `aria-live`, focus handling, and Escape-to-close. Disable repeated sends while a response is active and restore controls in `finally`.

- [x] **Step 5: Implement transport and citations.** POST `{ "question": "..." }` to `/api/chat/stream` using `fetch` and an `AbortController`. Parse SSE frames across chunk boundaries, append `delta` text to the current assistant node, render `sources` as anchors only after HTTPS `clockwrk.io` URL validation, and display safe server/network errors with a retry button.

- [x] **Step 6: Run frontend tests and lint.** Run `npm test`, `npm run test:coverage`, and `npm run lint`. Require Jest coverage of at least 85% lines, statements, and functions plus 80% branches for `app/static/widget.js`; expected result is no lint errors and all widget tests pass.

- [x] **Step 7: Commit the widget task.** Commit `app/static/widget.js`, `app/static/demo.html`, `tests/widget.test.js`, and JavaScript tool configuration with message `feat: add embeddable Clockwrk chat widget`.

## Task 5: Verify browser communication and document setup

**Files:** Create `tests/test_widget_browser.py`; create `README.md`; update `AI-LOG.md`.

- [x] **Step 1: Write a Playwright browser smoke test.** Start `uvicorn` on an ephemeral localhost port using the default unavailable provider. Open `/demo` in Chromium, open the chat, send `Good morning`, and assert the streamed assistant text appears. Send a knowledge question and assert the panel presents its retryable error without crashing.

- [x] **Step 2: Exercise the configurable API base.** In a browser test page, load `/widget.js` with `data-api-url` set to the running test API on a separate `localhost` origin and assert requests go to that base. The demo page exercises the default script-origin base. jsdom also checks invalid config fallback.

- [x] **Step 3: Document local setup.** In `README.md`, explain Python 3.11+, `python -m venv .venv`, activation, `python -m pip install -e '.[dev]'`, `python -m playwright install chromium`, environment variables `CORS_ORIGINS` and `RETRIEVAL_TOP_K`, and `python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000`. Link `/demo`, show the exact requested script tag, and show a tag with `data-api-url` override. State that greetings work now and knowledge questions require a future provider.

- [x] **Step 4: Run browser and full verification.** Run `python -m pytest tests/test_widget_browser.py -q`, `python -m pytest --cov=app --cov-report=term-missing --cov-fail-under=90`, `npm test`, `npm run test:coverage`, `npm run lint`, `python -m black --check app tests`, `python -m ruff check app tests`, and `python -m mypy --strict app`. Expected: Python coverage is at least 90%, Jest line/statement/function coverage is at least 85% with at least 80% branches, and all checkers report no issues.

- [x] **Step 5: Update the AI log and inspect final state.** Record implemented files and actual test/lint results in `AI-LOG.md`; note that the RAG and LLM provider were not supplied or verified. Run `git diff --check`, inspect `git status --short`, and confirm README commands and widget URLs match the implementation.

- [ ] **Step 6: Commit the documentation and browser verification.** Commit `README.md`, `tests/test_widget_browser.py`, and `AI-LOG.md` with message `docs: document Clockwrk chatbot setup`.

## Spec coverage self-review

- Backend configuration, local CORS, app factory, health, chat, streaming, validation, safe errors, service boundary, greeting bypass, and future provider injection are Tasks 1–3.
- Shadow DOM, configurable endpoint, responsive styles, accessibility, loading/error behavior, streaming, citations, and the gray “website here” page are Task 4.
- API, greeting, SSE, source validation, frontend communication, README, and AI log requirements are Tasks 1–5.
- RAG retrieval and LLM integration remain explicitly deferred, consistent with the approved scope.

## Plan self-review

- No placeholder implementation steps remain; task files, interfaces, commands, and expected outcomes are listed.
- CORS uses a localhost-only regex and explicitly configured extra origins with credentials disabled.
- `ChatEvent` fields and `ChatService` method names match across the service and route tasks.
- The widget test coverage target is scoped to the widget source; browser communication is separately exercised with Playwright.
