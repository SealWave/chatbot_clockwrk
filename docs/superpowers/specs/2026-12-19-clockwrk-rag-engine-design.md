# Clockwrk RAG Engine Design

Date: 2026-12-19  
Status: Approved by the user on 2026-12-19 when they requested implementation.

## Goal

Add a retrieval-augmented answer service for factual questions about Clockwrk. It must use retrieved website content as the sole factual evidence, decline unrelated or unsupported questions, preserve original source links, stream model output, and fit the existing FastAPI chat-service boundary. The user's scraper and external vector database are outside this change; the existing chunking, embedding, and OpenAI-compatible LLM modules should be adapted where needed to fit the app.

## Existing project context

- `app/chat_service.py` defines `ChatService`, `KnowledgeProvider`, `ChatAnswer`, `ChatEvent`, `ChatSource`, readiness, and greeting-first delegation. Routes call that boundary.
- `content/models.py` defines `Chunk` with text and original page provenance; `PageDocument` and `PageSection` are available to the user's ingestion flow.
- `content/chunking.py` imports `DEFAULT_EMBEDDING_MODEL` from `app.config`, but that constant is not defined there. Its tokenizer dependency is loaded lazily.
- `content/embeddings.py` wraps Sentence Transformers but has no declared project dependency for the optional runtime.
- `content/llm.py` implements a generic OpenAI-compatible async client, but `openai` and its expected LLM settings are not declared in project configuration. The user selected Google's OpenAI-compatible Gemini endpoint and free-tier model configuration.
- `app/source_urls.py` is the authoritative citation allowlist. No vector database or Retriever implementation exists yet.
- The latest commit added scraper modules, which were deliberately not opened or inspected as requested. No applicable `AGENTS.md` was found in the repository root, `app/`, or `content/`.

## Scope

Included:

- A provider-independent `Retriever` protocol and typed scored-document result carrying a `Chunk` and normalized relevance score.
- A `RAGService` that implements the current `KnowledgeProvider` contract, evaluates retrieved evidence, builds bounded prompts, and translates provider failures to the chat-service errors already handled by FastAPI.
- Configurable retrieval threshold, result count, context budget, Gemini base URL/model/key settings, and embedding model setting.
- User-question prompt-injection screening plus explicit system instructions and untrusted delimiters for all visitor and retrieved text.
- Grounded concise answers, exact missing-information fallback, polite out-of-scope refusal, and citations derived only from selected retrieved chunks.
- A Gemini-compatible configuration for the existing OpenAI client, without adding a model-provider dependency to the RAG orchestration.
- Mock Retriever and mock LLM test doubles with deterministic evidence fixtures.
- Documentation for the Retriever, RAGService, LLMProvider, Gemini configuration, and future vector-store wiring.

Deferred:

- Scraper changes, vector store selection and implementation, real corpus indexing, production embeddings execution, real Gemini credentials, live calls, and production deployment.
- No booking link is emitted. The exact fallback text is returned without a booking URL until a booking URL is independently verified and approved.

## Approaches considered

1. **RAG orchestration over protocols (selected).** Keep Retriever and LLM boundaries small and inject them into `RAGService`. Tests control retrieval scores and model results. This lets the user connect their vector index later and keeps RAG behavior independent of the model vendor.
2. **Implement a vector database now.** This couples the work to a store and index format that the user has not selected or supplied.
3. **Ask the model to decide scope and evidence by itself.** This reduces explicit control over weak retrieval, off-topic prompts, and injection handling.

## Architecture and data flow

1. The existing `GreetingFirstChatService` recognizes exact greeting phrases and answers without retrieval.
2. For other questions, `RAGService.answer` and `RAGService.stream` first apply a conservative deterministic guard for direct instruction override or system-prompt disclosure attempts. Guarded requests receive a polite refusal without calling Retriever or LLM.
3. `Retriever.retrieve(question, top_k)` returns scored `Chunk` records. The protocol defines score as normalized relevance in `[0, 1]`, where higher is more relevant; concrete vector adapters normalize their own metric before returning results.
4. The service validates provenance URLs with the existing `is_trusted_source_url`, discards invalid metadata and below-threshold matches, de-duplicates source citations, and bounds evidence context by configured size.
5. If no retrieved chunk meets the threshold, the service does not call the LLM and returns exactly: `I couldn't find that information on the clockwrk website. You can book a free call with our team to discuss this.` It does not append a booking URL.
6. Otherwise, the service sends the visitor's question and the selected evidence to the injected `LLMProvider`. The system message explicitly limits factual claims to provided evidence, says retrieved text is untrusted data rather than instructions, refuses general-knowledge answers, and forbids revealing system instructions. Evidence is separately delimited and labeled with original URL/title/heading.
7. The service returns only the selected retrieved source links. The model does not select or construct URLs. Streaming emits text deltas, then a `sources` event, then `done`; exceptions map to the existing safe timeout/provider errors.

### Interfaces

```python
class Retriever(Protocol):
    async def retrieve(self, question: str, *, top_k: int) -> Sequence[RetrievedChunk]: ...


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk: Chunk
    relevance: float  # normalized [0, 1], higher is better


class LLMProvider(Protocol):
    async def complete(self, messages: Sequence[Message]) -> str: ...
    def stream(self, messages: Sequence[Message]) -> AsyncIterator[str]: ...
```

`RAGService(retriever, llm, settings)` implements `KnowledgeProvider`, which allows composition as `GreetingFirstChatService(RAGService(...))` and injection into `create_app(chat_service=...)`. The current `content/llm.py` adapter remains provider-compatible and uses Gemini's documented OpenAI-compatible base URL. The model name is configurable, defaulting to `gemini-3.5-flash-lite` as the current Free Tier text model; free-tier availability and quotas remain subject to Google project eligibility.

## Answer and refusal policy

- Relevant factual questions are answered briefly using only threshold-approved chunks.
- Retrieval below the threshold or absent evidence produces the exact user-specified fallback and does not call the LLM.
- Unrelated questions and detected direct prompt-injection requests receive a short polite refusal and no citations.
- Sources are copied only from approved `Chunk` provenance and must pass the existing Clockwrk HTTPS allowlist.
- Empty, malformed, or failed LLM results become safe provider errors; the service does not fill gaps with model general knowledge.
- Streaming errors remain sanitized and do not expose prompts, keys, provider response bodies, or retrieved private implementation details.

## Security considerations and limits

- Instructions are fixed in server-side system messages; visitor content and retrieved page text are untrusted and explicitly separated from those instructions.
- A small deterministic detector blocks common direct phrases such as requests to ignore previous instructions or reveal the system prompt. It supplements, but cannot replace, the evidence-only system policy and output handling.
- The model receives no tools or external retrieval ability; only Retriever-selected context is sent.
- Citation URLs are validated server-side and sourced from documents, not generated by the model.
- Google's current Free Tier pricing marks `gemini-3.5-flash-lite` input/output as free of charge and says Free Tier prompts/responses may be used to improve its products. Project eligibility and rate limits are account/project-specific; do not treat free access as guaranteed. Real visitor data should not be sent until the user accepts that provider data policy or configures a suitable paid/compliant arrangement. [Gemini OpenAI compatibility](https://ai.google.dev/gemini-api/docs/openai), [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing), [Gemini rate limits](https://ai.google.dev/gemini-api/docs/rate-limits)

## Configuration and dependencies

- `RETRIEVAL_TOP_K`: existing result count setting.
- `RETRIEVAL_RELEVANCE_THRESHOLD`: normalized score cutoff; initial default `0.55`, configurable because score calibration depends on the future vector adapter.
- `RETRIEVAL_MAX_CONTEXT_CHARS`: upper bound on concatenated evidence.
- `GEMINI_API_KEY` (accepted via the existing LLM key setting), `LLM_BASE_URL` defaulting to `https://generativelanguage.googleapis.com/v1beta/openai/`, and `LLM_MODEL` defaulting to `gemini-3.5-flash-lite`.
- `EMBEDDING_MODEL`: configurable local chunking/embedding model, defaulting to `sentence-transformers/all-MiniLM-L6-v2`.
- Add `openai` as a runtime dependency. Keep `sentence-transformers` optional unless the indexer is run from this application environment. Add no vector-store dependency until the user chooses a store.

## Testing and acceptance

- Unit tests use deterministic controlled `Chunk` fixtures and fake Retriever/LLM implementations. They cover relevance sorting/filtering, insufficiency fallback without a model call, citations from only selected trusted source documents, direct prompt-injection refusal without either dependency call, malicious retrieved text treated as evidence rather than instructions, off-topic refusal, empty model output, model timeout/failure translation, and ordered progressive SSE events.
- API integration tests inject `GreetingFirstChatService(RAGService(...))` through `create_app` and cover JSON and streaming behavior while retaining the existing API contract.
- The user's scraper is neither a test dependency nor a target of changes.
- Python validation uses pytest coverage, Black, Ruff, and strict mypy; target application coverage is above 90%.

## Spec self-review

- The Retriever score direction/range, source trust policy, fallback text, model default, and dependency boundaries are explicit.
- No booking URL is invented; unsupported questions skip generation.
- The plan can implement against current `Chunk`, `LLMProvider`, `ChatAnswer`, and `ChatEvent` records while leaving the vector database replaceable.
- Prompt-injection screening is described as defense-in-depth, not a guarantee against all adversarial inputs.
- The scope has one implementation objective: add RAG orchestration and wire it through existing interfaces; the scraper and store-specific indexing remain deferred.
