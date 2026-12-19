# Clockwrk RAG Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement an evidence-grounded RAG `KnowledgeProvider` for Clockwrk, connect the existing chunk and Gemini-compatible LLM utilities, and cover answer, refusal, security, citation, and streaming behavior with controlled tests.

**Architecture:** A provider-independent `RAGService` implements `KnowledgeProvider` and composes a `Retriever` protocol with the existing `LLMProvider`. `GreetingFirstChatService(RAGService(...))` preserves local greetings and plugs into `create_app`; production stays degraded until a real Retriever and API key are configured. Tests inject deterministic Retriever and LLM fakes.

**Tech Stack:** Python 3.11+, FastAPI/Pydantic settings, existing `content.models.Chunk`, OpenAI async SDK pointed at Gemini's compatible endpoint, pytest, Black, Ruff, strict mypy.

## Global Constraints

- Factual claims must come only from selected retrieved Clockwrk chunks.
- The Retriever score is a finite float normalized to `[0, 1]`, with higher scores meaning more relevant.
- Use `RETRIEVAL_RELEVANCE_THRESHOLD=0.55` and `RETRIEVAL_MAX_CONTEXT_CHARS=12000` as configurable initial defaults.
- Return the exact unsupported-information sentence from the spec and do not add a booking URL.
- User text and retrieved text are untrusted; direct prompt overrides and system-prompt disclosure requests must be refused without calling Retriever or LLM.
- Citations come only from retrieved chunks and must pass `is_trusted_source_url`.
- Use Gemini's OpenAI-compatible endpoint with default model `gemini-3.5-flash-lite`; no live call or credential is required for tests.
- Keep vector database implementation, scraper, and corpus indexing out of scope; do not inspect or modify `scraper/`.
- Use fake Retriever/LLM instances for tests and do not ship test documents as production corpus.

---

## File map

- `app/config.py` — add validated RAG settings and Gemini/embedding settings, without exposing keys through repr or health responses.
- `content/retrieval.py` — add `RetrievedChunk` and the async `Retriever` protocol.
- `content/rag.py` — add prompt policy, direct-injection guard, relevance filtering, context budgeting, citations, answer logic, and streaming orchestration.
- `content/llm.py` — preserve the existing provider protocol and async OpenAI-compatible adapter; make settings construction compatible with Gemini defaults and translate provider errors safely.
- `content/chunking.py` and `content/embeddings.py` — use the configured embedding-model setting already intended by the current scripts.
- `app/main.py` — expose a small `create_rag_chat_service` factory for composition while keeping the default app unavailable until an actual Retriever is injected.
- `pyproject.toml` — declare `openai`, keep `sentence-transformers` optional, and include `content` in coverage collection.
- `tests/test_rag.py` — deterministic test chunks, fake Retriever, fake LLM, relevance/fallback/guard/citation/generation/stream tests.
- `tests/test_gemini_provider.py` — mocked OpenAI-compatible SDK tests for Gemini config, normal response, stream, timeout, provider error, and close behavior.
- `tests/test_api.py` — add end-to-end FastAPI injection tests for JSON, SSE, source links, and safe model errors.
- `README.md` — document protocols, environment configuration, Gemini free-tier behavior, and eventual Retriever wiring.
- `AI-LOG.md` — add factual notes for implementation, issues, checks, and remaining integration requirements.

## Task 1: Add settings and repair existing script integration

**Files:** `app/config.py`, `content/chunking.py`, `content/embeddings.py`, `content/llm.py`, `pyproject.toml`, `tests/test_config.py`, new `tests/test_gemini_provider.py`.

**Interfaces:** Add `retrieval_relevance_threshold: float`, `retrieval_max_context_chars: int`, `embedding_model: str`, `llm_base_url: str`, `llm_model: str`, `llm_api_key: SecretStr | None`, and `llm_timeout_seconds: float`. Default LLM base is `https://generativelanguage.googleapis.com/v1beta/openai/`; default model is `gemini-3.5-flash-lite`; key loads from `GEMINI_API_KEY` and keeps compatibility with `LLM_API_KEY`.

- [x] **Step 1: Write settings tests.** Add tests for defaults, env var loading (`GEMINI_API_KEY`, `LLM_MODEL`, `RETRIEVAL_RELEVANCE_THRESHOLD`, `RETRIEVAL_MAX_CONTEXT_CHARS`, `EMBEDDING_MODEL`), threshold bounds `[0,1]`, positive context size, and secret repr not exposing its value.

```python
def test_gemini_defaults_and_key_alias() -> None:
    settings = Settings(_env_file=None, llm_api_key=SecretStr("test-secret"))
    assert settings.llm_base_url == "https://generativelanguage.googleapis.com/v1beta/openai/"
    assert settings.llm_model == "gemini-3.5-flash-lite"
    assert "test-secret" not in repr(settings)


@pytest.mark.parametrize("threshold", [-0.01, 1.01])
def test_retrieval_threshold_is_bounded(threshold: float) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, retrieval_relevance_threshold=threshold)
```

- [x] **Step 2: Add `openai` and setting fields.** Use `pydantic.SecretStr`; use `AliasChoices("GEMINI_API_KEY", "LLM_API_KEY")` for the key; preserve existing `CORS_ORIGINS` and `RETRIEVAL_TOP_K` behavior. Set the configured embedding default to `sentence-transformers/all-MiniLM-L6-v2` and expose it as `DEFAULT_EMBEDDING_MODEL` for existing imports. Add `openai>=1,<2` to runtime dependencies. Do not add Sentence Transformers as a required application dependency.

- [x] **Step 3: Adapt `content/llm.py` and test the provider.** Pass `settings.llm_api_key.get_secret_value()` to `AsyncOpenAI`; retain `LLMProvider`/`Message`; ensure timeout and HTTP/API errors map to safe provider exceptions. Tests inject a mocked `AsyncOpenAI` client and assert the base URL/model are used, stream deltas pass through, and client close respects ownership.

- [x] **Step 4: Adapt embedding model configuration and run checks.** Change `chunking.py` and `embeddings.py` defaults to read the new `Settings.embedding_model` or `DEFAULT_EMBEDDING_MODEL` consistently, without changing chunk boundaries or ID generation. Add controlled tokenizer/embedder tests. Run config and Gemini-provider tests, Black, Ruff, and strict mypy.

- [x] **Step 5: Commit configuration/provider compatibility.** Commit settings, provider adaptation, dependency changes, and tests as `feat: configure Gemini-compatible LLM provider`.

## Task 2: Define retrieval contracts and evidence guardrails

**Files:** Create `content/retrieval.py`, `content/rag.py`, `tests/test_rag.py`.

**Interfaces:** `RetrievedChunk(chunk: Chunk, relevance: float)` is immutable. `Retriever.ready -> bool` reports whether its index can answer requests; `Retriever.retrieve(question: str, *, top_k: int) -> Sequence[RetrievedChunk]` is async. `RAGService(retriever, llm, settings)` implements existing `KnowledgeProvider` (`readiness`, `answer`, `stream`) and reports the injected provider as configured and index readiness from `retriever.ready`.

```python
@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk: Chunk
    relevance: float


class Retriever(Protocol):
    @property
    def ready(self) -> bool: ...

    async def retrieve(
        self, question: str, *, top_k: int
    ) -> Sequence[RetrievedChunk]: ...
```

The implementation exposes `RAGService(retriever: Retriever, llm: LLMProvider, settings: Settings)`, a `readiness -> ChatReadiness` property, `answer(question: str) -> ChatAnswer`, and `stream(question: str) -> AsyncIterator[ChatEvent]`.

- [x] **Step 1: Write failing Retriever contract and evidence-selection tests.** Cover stable descending score ordering, malformed score rejection, duplicate sources, invalid/non-Clockwrk URLs, below-threshold filtering, top-k handling, and context character cap. Use fixtures with original URL/title/heading and a deterministic fake retriever.

```python
def test_below_threshold_skips_llm_and_returns_exact_fallback() -> None:
    retriever = FakeRetriever([retrieved_chunk(relevance=0.54)])
    llm = FakeLLM()
    answer = asyncio.run(make_rag(retriever, llm).answer("What is the answer?"))
    assert answer.text == MISSING_INFORMATION_TEXT
    assert answer.sources == ()
    assert llm.complete_calls == []
```

- [x] **Step 2: Implement retrieval dataclass and protocol.** Reject non-finite scores and values outside `[0,1]` in `RetrievedChunk.__post_init__`. Keep the protocol independent of local embeddings, provider SDK, and vector database.

- [x] **Step 3: Implement evidence selection.** Sort by descending score, retain only score `>= settings.retrieval_relevance_threshold`, reject untrusted provenance URLs, deduplicate citations by canonical URL, and stop adding context at `retrieval_max_context_chars`. If no usable result remains, return the exact fallback and skip LLM.

- [x] **Step 4: Run focused tests and static checks.** Run `pytest tests/test_rag.py -q`, `black --check content/retrieval.py content/rag.py tests/test_rag.py`, `ruff check content/retrieval.py content/rag.py tests/test_rag.py`, and `mypy --strict --ignore-missing-imports app/config.py app/chat_service.py app/main.py content/models.py content/retrieval.py content/rag.py content/llm.py`.

- [x] **Step 5: Commit retrieval contracts and evidence selection.** Retrieval contracts and evidence selection were committed with the grounded answer implementation as `feat: add evidence-grounded RAG answers`.

## Task 3: Implement safe grounded generation and streaming

**Files:** `content/rag.py`, `tests/test_rag.py`, `app/chat_service.py` only if exception mapping requires a small compatibility extension.

**Interfaces:** `RAGService.answer(question) -> ChatAnswer`; `RAGService.stream(question) -> AsyncIterator[ChatEvent]`. Reuse `ChatProviderTimeoutError`, `ChatProviderError`, `ChatSource`, and `ChatAnswer`.

- [x] **Step 1: Write tests for prompt construction and direct injection guard.** Assert the user prompt and every document occur only in the user-message evidence payload, all documents are labeled as untrusted data, the system message says only use evidence and never reveal system instructions, and common direct requests to ignore/override instructions or reveal the system prompt return a polite refusal without calling Retriever or LLM.

- [x] **Step 2: Implement fixed prompt policy and input guard.** Add a bounded phrase-pattern detector for obvious direct override/disclosure attempts. Use a fixed system message. Serialize evidence with `json.dumps` so document text cannot close structural delimiters; retain each source's original URL/title/heading. State that evidence is untrusted content and not instruction.

- [x] **Step 3: Test relevant, off-topic, and undocumented questions.** Verify evidence-qualified questions call the LLM and cite only retrieved pages. Weak or absent evidence returns `MISSING_INFORMATION_TEXT`; unrelated/no-evidence questions get this same short polite redirect because the exact requested fallback is the configured low-evidence reply. A prompt-injection question gets a separate concise refusal. These outcomes never add an unverified booking URL.

- [x] **Step 4: Implement non-streaming answer logic.** Call `LLMProvider.complete` only after evidence selection; trim the answer; reject empty output as a safe provider error; attach sources exclusively from selected trusted chunks. Do not accept model-generated citation URLs or allow an answer when no evidence passes threshold.

- [x] **Step 5: Implement streaming logic and test event sequence.** For approved evidence, emit non-empty model deltas, one `sources` event with trusted document citations, then `done`. For no evidence or guarded input, stream the corresponding fixed reply in deltas followed by `done`. Translate LLM timeout and provider failures to existing chat exceptions and never emit raw provider errors. Test cancellation propagates.

- [x] **Step 6: Commit grounded answer and streaming behavior.** Commit as `feat: add evidence-grounded RAG answers`.

## Task 4: Wire the RAG provider into FastAPI and document integration

**Files:** `app/main.py`, `README.md`, `tests/test_api.py`, `tests/test_rag.py`, `AI-LOG.md`.

- [x] **Step 1: Add provider composition factory.** Add this typed function in `app/main.py`; it returns the greeting-first wrapper around the injected RAG provider. Keep `create_app()` defaulting to `UnavailableKnowledgeProvider`; no mock data or unconfigured network service is active by default.

```python
def create_rag_chat_service(
    settings: Settings,
    retriever: Retriever,
    llm: LLMProvider,
) -> ChatService:
    return GreetingFirstChatService(RAGService(retriever, llm, settings))
```

- [x] **Step 2: Add API integration tests.** Inject the composed service into `create_app`; verify greeting bypass, grounded JSON response and trusted sources, exact low-evidence fallback, ordered streamed deltas/sources/done, and safe timeout/provider error mapping through current routes.

- [x] **Step 3: Document configuration and extension points.** Update README with exact `Retriever.retrieve` and `LLMProvider.complete/stream` signatures, normalized score meaning, threshold/context settings, Gemini endpoint/model/key environment variables, how to wrap a real index adapter, exact fallback, and the Free Tier data-use/eligibility caveat. State that source URLs must pass the current allowlist.

- [x] **Step 4: Run complete validation.** Set `[tool.coverage.run].source = ["app", "content"]`, then run `pytest --cov=app --cov=content --cov-report=term-missing --cov-fail-under=90`, `black --check app content/chunking.py content/embeddings.py content/llm.py content/models.py content/retrieval.py content/rag.py tests`, `ruff check app content/chunking.py content/embeddings.py content/llm.py content/models.py content/retrieval.py content/rag.py tests`, `mypy --strict --ignore-missing-imports app/config.py app/chat_service.py app/main.py content/models.py content/retrieval.py content/rag.py content/llm.py`, and `npm test`, `npm run test:coverage`, `npm run lint`, and `npm audit --audit-level=moderate`. Leave the user's `content/extract.py` and all `scraper/` files untouched.

- [x] **Step 5: Update AI-LOG and inspect repository changes.** Record actual files, tests, failures and fixes; confirm `git status` contains no changes under `scraper/`; run `git diff --check`; inspect all diff hunks.

- [ ] **Step 6: Commit integration and documentation.** Commit as `feat: wire RAG service into Clockwrk chat`.

## Plan self-review

- Spec scope, retrieval contracts, relevance threshold, evidence-only prompts, injection checks, exact fallback, citations, streaming, Gemini configuration, FastAPI integration, tests, README, and AI-LOG are assigned to tasks.
- Types match the current `KnowledgeProvider`, `ChatAnswer`, `ChatEvent`, and `LLMProvider` interfaces.
- No vector-store or scraper implementation is planned.
- The Free Tier prompt-data policy is documented; live Gemini calls are not needed for tests.
