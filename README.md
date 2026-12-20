# Clockwrk Chatbot

FastAPI chat API, provider-independent RAG service, local Chroma index, Gemini-compatible answer generation, and a vanilla JavaScript widget isolated with Shadow DOM.

## Requirements and setup

- Python 3.11 or newer
- Node.js 20 or newer for widget checks
- Chromium for the Playwright browser check

Install the application, development tools, and optional local indexing dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev,scraper]'
# CPU-only machines: install a CPU-only PyTorch wheel compatible with your Python here.
python -m pip install -e '.[indexing]'
python -m playwright install chromium
npm ci
```

For API/widget only, install `.[dev]`; Chroma and Sentence Transformers are optional. Copy `.env.example` to `.env` in the repository root and add `GEMINI_API_KEY` for live generation. The settings loader reads that file automatically; real environment variables take precedence. A blank key is treated as unconfigured. `.env`, `/data/chroma/`, and `/data/scraped/` are Git-ignored.

If startup stays degraded, install the indexing extra, confirm `CHROMA_PERSIST_DIRECTORY` is writable, and verify the API key is nonblank. If the local embedding model cannot load, confirm network access for the first model download or pre-cache the configured Sentence Transformers model. API-only startup does not load model weights.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `CORS_ORIGINS` | `[]` | Explicit JSON array of allowed HTTP(S) origins. Localhost is allowed for development. |
| `GEMINI_API_KEY` | unset | Gemini key; `LLM_API_KEY` is an alias. |
| `LLM_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta/openai/` | OpenAI-compatible Gemini endpoint. |
| `LLM_MODEL` | `gemini-3.5-flash-lite` | Model identifier. |
| `LLM_TIMEOUT_SECONDS` | `30` | Model timeout, maximum 300 seconds. |
| `RETRIEVAL_TOP_K` | `5` | Result limit from 1 to 20. |
| `RETRIEVAL_RELEVANCE_THRESHOLD` | `0.35` | Minimum normalized evidence score; set to retain relevant FAQ matches from the current local Clockwrk index. |
| `RETRIEVAL_MAX_CONTEXT_CHARS` | `12000` | Maximum serialized context sent to the model. |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding and tokenizer model. |
| `CHROMA_PERSIST_DIRECTORY` | `./data/chroma` | Persistent local index directory. |
| `CHROMA_COLLECTION_NAME` | `clockwrk_pages` | Cosine-similarity collection name. |
| `CHUNK_TARGET_TOKENS` | `180` | Chunk target token count. |
| `CHUNK_OVERLAP_TOKENS` | `30` | Chunk overlap; must be smaller than target. |
| `EMBEDDING_BATCH_SIZE` | `32` | Local document/query embedding batch size. |
| `INDEX_WRITE_BATCH_SIZE` | `64` | Chroma write batch size. |

## Run the app

```bash
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open [http://localhost:8000/demo](http://localhost:8000/demo) for the gray “website here” demo page and floating chat widget. API docs are at [http://localhost:8000/docs](http://localhost:8000/docs).

`GET /api/health`, `POST /api/chat`, and `POST /api/chat/stream` are available. Greetings are answered locally even if the index is empty or unavailable. When a Gemini key and the Chroma dependency exist, `app.main:app` composes the indexed Retriever and RAG service; model weights load lazily on first query. Without configuration the app stays safely degraded. Common prompt-injection attempts and clear unrelated queries are refused before retrieval. Knowledge answers require trusted evidence above the relevance threshold.

Embed the widget with:

```html
<script src="http://localhost:8000/widget.js"></script>
```

When the widget script and API use separate hosts, set `data-api-url` on the script element. The widget streams response deltas and renders only verified Clockwrk source links.

## RAG and replaceable interfaces

`content.retrieval.Retriever` accepts a question and returns `RetrievedChunk(chunk, relevance)` values, where relevance is a normalized float in `[0, 1]`. `content.llm.LLMProvider` exposes asynchronous `complete(messages)` and streaming `stream(messages)` methods. `OpenAICompatibleProvider` implements that interface through the OpenAI SDK using Gemini's compatible endpoint. The RAG service depends on those contracts rather than a vector database or provider SDK.

The indexed integration is assembled by `content.runtime.build_indexed_chat_service(settings, store=None, embedder=None, llm=None)`. `app.main.create_app(settings, chat_service)` remains available for injected implementations and tests. `app.main.create_local_app()` selects the local index when configured. Visitor messages and retrieved page text are untrusted. Direct instruction overrides are blocked, evidence below threshold is discarded, trusted-source validation controls citations, and missing evidence returns exactly:

> I couldn't find that information on the clockwrk website. You can book a free call with our team to discuss this.

When the exact missing-information fallback appears, the widget appends a **Contact the team** button linking to [Clockwrk's discovery call page](https://clockwrk.io/book-a-call).

## Scraper JSONL handoff and ingestion

The Scrapy spider is an optional project package and exports schema-v1 records that the indexer validates. Install its dependency and crawl the two allowlisted pages with the conservative settings in `scraper/settings.py`:

```bash
SCRAPY_SETTINGS_MODULE=scraper.settings python -m scrapy crawl clockwrk \
  -O data/scraped/clockwrk.jsonl
```

This follows `robots.txt`, uses a one-second delay and one concurrent request, and writes a UTF-8 JSON Lines snapshot. Index that full snapshot locally:

```bash
python -m content.ingest --input data/scraped/clockwrk.jsonl
```

The scraper is a separate package from the API; install `.[scraper]` when running it. Export records use this shape:

```json
{
  "schema_version": 1,
  "title": "Clockwrk Services",
  "original_url": "https://clockwrk.io/services",
  "canonical_url": "https://clockwrk.io/services",
  "fetched_at": "2026-12-20T12:00:00Z",
  "content_hash": "<lowercase sha256 of normalized page values>",
  "sections": [
    {"heading": "Websites", "text": "Readable page text...", "source_url": "https://clockwrk.io/services"}
  ]
}
```

The hash covers normalized `{canonical_url, title, sections}` JSON using UTF-8, `ensure_ascii=False`, sorted keys, and compact separators. Timestamps need a timezone. All original, canonical, and section source URLs must pass the application's Clockwrk URL allowlist. The parser normalizes Unicode NFC and horizontal whitespace while preserving paragraph breaks. Invalid rows report the filename and line without printing page content.

Index a complete site snapshot:

```bash
python -m content.ingest --input data/scraped/clockwrk.jsonl
```

The default complete-snapshot mode validates the input and prepares all required embeddings before writing. It upserts new/changed chunks, then removes stale chunks. Use `--upsert-only` for partial exports; it keeps pages absent from that input. `--rebuild` re-chunks and re-embeds every included page before reconciliation. Combine it with `--upsert-only` to rebuild only supplied pages without removing other pages. An explicitly empty complete snapshot removes every current chunk, so verify the input and backups before running it.

Chunks have stable IDs. Unchanged content hashes skip embedding. Sentence Transformers uses `encode_document`/`encode_query` where available, with a compatible fallback, and normalizes vectors before Chroma storage. The async Retriever offloads synchronous embedding and Chroma work from FastAPI's event loop. Chroma cosine distance is converted to normalized relevance; RAG enforces the configured threshold and creates citations from the original trusted source URLs.

## Evaluation

Run the offline evaluation:

```bash
python -m content.evaluate --mode mock
```

The checked-in question file contains exactly 15 cases. `evaluation/clockwrk_snapshot.jsonl` is a controlled fixture used for deterministic source lookup. Mock mode uses a deterministic fixture Retriever and fake LLM, then reports per-case expected and actual behavior, pass count, and percentage. This checks the RAG boundary, expected facts, refusal behavior, and citations. It does **not** measure semantic vector search or real Gemini response quality. Greetings are tested separately so the 15-case count stays fixed.

Live evaluation is opt-in:

```bash
python -m content.evaluate --mode live
```

It requires the indexing extra, a populated local Chroma collection, and `GEMINI_API_KEY`. Eligible cases make live model requests; output varies by model and corpus. Do not run it in routine CI.

For a short demo recording, open `/demo`, send “Good morning,” ask about request delivery time and show its source link, ask about the undocumented internal app to show the fallback, then resize to a phone viewport and reopen the widget.

The completed 1 minute 57 second walkthrough is available at [deliverables/clockwrk-chatbot-demo.mp4](deliverables/clockwrk-chatbot-demo.mp4). It shows two grounded answers with source questions, an off-topic refusal, and the mock evaluator output.

## Gemini cost estimate

Checked on 2026-12-20, Google's pricing page lists standard paid-tier `gemini-3.5-flash-lite` at $0.30 per million input tokens and $2.50 per million output tokens. Assuming 2,000 input and 200 output tokens per answer:

```text
(2,000 × $0.30 + 200 × $2.50) / 1,000,000 = $0.0011 per answer
```

The current pricing page lists free input and output for this model on the Free Tier, subject to availability, eligibility, and rate limits. Free Tier content may be used to improve Google's products; Paid Tier content is not used for that purpose. Local embeddings have no hosted embedding-token fee. This estimate excludes retry traffic, taxes, machine power, storage, and token-count variation. Prices and terms can change. See [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing) and [Gemini OpenAI compatibility](https://ai.google.dev/gemini-api/docs/openai).

## Project explanation

Clockwrk's chatbot accepts visitor questions through a FastAPI API and a small embeddable browser widget.
Scraped pages use a validated JSONL handoff, are split into source-linked chunks, and receive local Sentence Transformers embeddings.
Chroma stores those vectors and returns relevant evidence for each question.
RAG rejects weak or untrusted evidence before calling the configured Gemini-compatible LLM.
Answers use website evidence and include clickable links to the original trusted pages.

## Verification

```bash
.venv/bin/pytest --cov=app --cov=content --cov-report=term-missing --cov-fail-under=90
.venv/bin/python -m content.evaluate --mode mock
npm test
npm run test:coverage
npm run lint
.venv/bin/black --check app content tests
.venv/bin/ruff check app content tests --exclude content/extract.py
.venv/bin/mypy --strict --python-version 3.14 app/config.py app/chat_service.py app/main.py app/routes.py app/schemas.py app/source_urls.py content/chroma_retriever.py content/chroma_store.py content/chunking.py content/embeddings.py content/evaluate.py content/ingest.py content/llm.py content/models.py content/rag.py content/retrieval.py content/runtime.py content/scraper_schema.py
npm audit
```

The mypy command covers production app/content modules; `content/extract.py` remains the separate scraper integration. The Python 3.14 override accommodates the interpreter and installed third-party stubs used for this checkout. The browser check requires Playwright Chromium or a system Chromium installation.
