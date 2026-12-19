# Clockwrk Chatbot Application

FastAPI chatbot for Clockwrk with an evidence-grounded RAG service, a replaceable
retrieval interface, a Gemini-compatible model client, and an embeddable vanilla
JavaScript widget. Greetings are handled locally; factual responses use trusted
website chunks returned by the injected Retriever.

## Requirements

- Python 3.11 or newer
- Node.js 20 or newer and npm
- Chromium for browser-level checks

## Local setup

Create a virtual environment and install the Python app plus development tools:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
python -m playwright install chromium
```

Install local embedding support only when running the supplied chunking/indexing
utilities:

```bash
python -m pip install -e '.[indexing]'
```

Install JavaScript development dependencies for widget tests and linting:

```bash
npm ci
```

The API reads configuration from environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `CORS_ORIGINS` | `[]` | JSON array of explicitly allowed HTTP(S) origins. Localhost origins are allowed for development. |
| `RETRIEVAL_TOP_K` | `5` | Positive retrieval result limit, from 1 to 20. |
| `RETRIEVAL_RELEVANCE_THRESHOLD` | `0.55` | Minimum normalized Retriever score. Scores are between 0 and 1; higher means more relevant. |
| `RETRIEVAL_MAX_CONTEXT_CHARS` | `12000` | Maximum serialized evidence size sent to the model. |
| `GEMINI_API_KEY` | unset | Gemini API key. `LLM_API_KEY` remains an accepted alias. |
| `LLM_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta/openai/` | OpenAI-compatible Gemini endpoint. |
| `LLM_MODEL` | `gemini-3.5-flash-lite` | Configurable model identifier. |
| `LLM_TIMEOUT_SECONDS` | `30` | Positive model request timeout, at most 300 seconds. |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local tokenizer/embedding model used by the content utilities. |

For example, allow a separate local frontend origin with:

```bash
export CORS_ORIGINS='["http://localhost:3000"]'
```

Start the local API and widget server:

```bash
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open [http://localhost:8000/demo](http://localhost:8000/demo) to see the gray
“website here” host page and the floating Clockwrk chat widget. The API docs are
available at [http://localhost:8000/docs](http://localhost:8000/docs).

## Embed the widget

Add this script to a page. The widget script origin is used as the API base:

```html
<script src="http://localhost:8000/widget.js"></script>
```

Set `data-api-url` when the API is hosted separately from the widget script:

```html
<script
  src="https://static.example.test/widget.js"
  data-api-url="https://api.example.test"
></script>
```

The widget creates an isolated Shadow DOM, so its styles do not depend on the
host page. It sends only the current question, streams response deltas over
`/api/chat/stream`, and only links approved HTTPS Clockwrk sources.

## API behavior

- `GET /api/health` reports provider and index readiness. It returns `degraded`
  until a knowledge provider is connected.
- `POST /api/chat` accepts `{"question": "..."}` (1–2000 nonblank characters)
  and returns a JSON answer with validated sources.
- `POST /api/chat/stream` accepts the same request and streams `delta`,
  `sources`, `done`, or sanitized `error` events as Server-Sent Events.
- “Hi”, “Hello”, “Hey”, “Good morning”, “Good afternoon”, and “Good evening”
  are answered without calling the knowledge provider.
- Other questions require a ready Retriever and configured LLM. The default app
  remains degraded until a real index is injected; it never serves mock content.

## RAG and provider integration

`content.retrieval.Retriever` defines the vector-store boundary:

```python
class Retriever(Protocol):
    @property
    def ready(self) -> bool: ...

    async def retrieve(
        self, question: str, *, top_k: int
    ) -> Sequence[RetrievedChunk]: ...
```

Return `RetrievedChunk(chunk, relevance)` values. `chunk` is the existing
`content.models.Chunk` with its original URL, title, and heading. `relevance`
must be normalized to `[0, 1]`, where higher means more relevant. The RAG layer
filters scores below `RETRIEVAL_RELEVANCE_THRESHOLD`, ignores untrusted URLs and
instruction-bearing chunks, de-duplicates source URLs, and caps prompt context.

`content.llm.LLMProvider` exposes async `complete(messages)` and
`stream(messages)` methods. `OpenAICompatibleProvider` implements it using the
OpenAI SDK pointed at Gemini's compatible endpoint. RAG orchestration depends
only on that protocol; tests inject a fake. Compose the pieces and pass them to
the app factory:

In your application assembly, instantiate the concrete Retriever you provide,
then compose the service:

```python
settings = Settings()
llm = OpenAICompatibleProvider(settings)
chat_service = create_rag_chat_service(settings, retriever, llm)
app = create_app(settings=settings, chat_service=chat_service)
```

The greetings wrapper remains in `create_rag_chat_service`, so greetings do not
depend on the index or Gemini. The default app continues to use
`UnavailableKnowledgeProvider` until a real Retriever is supplied.

When no selected source reaches the threshold, RAG skips the model and returns
exactly: “I couldn't find that information on the clockwrk website. You can book
a free call with our team to discuss this.” No booking link is appended; none
has been verified. Direct requests to override instructions or reveal the
system prompt are refused before retrieval. Visitor text and retrieved content
are treated as untrusted model input. Citations are derived from source metadata
and validated with `app/source_urls.py`.

Google currently lists `gemini-3.5-flash-lite` input and output as free on its
Gemini API Free Tier. Project eligibility and rate limits vary, so the model ID
is configurable. Google's pricing page says Free Tier prompts and responses may
be used to improve its products; avoid sending real visitor data until that
policy is accepted or a suitable alternative is selected. See [Gemini OpenAI
compatibility](https://ai.google.dev/gemini-api/docs/openai), [Gemini
pricing](https://ai.google.dev/gemini-api/docs/pricing), and [Gemini rate
limits](https://ai.google.dev/gemini-api/docs/rate-limits).

## Checks

```bash
.venv/bin/pytest --cov=app --cov=content --cov-report=term-missing --cov-fail-under=90
npm test
npm run test:coverage
npm run lint
.venv/bin/black --check app content/chunking.py content/embeddings.py content/llm.py content/models.py content/retrieval.py content/rag.py tests
.venv/bin/ruff check app content/chunking.py content/embeddings.py content/llm.py content/models.py content/retrieval.py content/rag.py tests
.venv/bin/mypy --strict --ignore-missing-imports app/config.py app/chat_service.py app/main.py content/models.py content/retrieval.py content/rag.py content/llm.py
npm audit
```

The browser check starts a local FastAPI server and exercises the widget in
Chromium. If the Playwright-managed browser is unavailable but system Chromium
is installed, the check can use that binary.
