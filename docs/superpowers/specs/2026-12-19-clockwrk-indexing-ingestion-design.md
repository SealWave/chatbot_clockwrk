# Clockwrk Embeddings, Ingestion, and Chroma Retrieval Design

**Date:** 2026-12-19
**Status:** Approved.
**Scope:** Connect local text processing, embeddings, persistent Chroma storage, and scraper ingestion to the existing Clockwrk RAG application.

## Goal

Complete the knowledge-indexing path for Clockwrk while preserving the existing FastAPI, chat-widget, RAG, and LLM interfaces. The Scrapy crawler and LLM client remain owned by the user. This work defines the crawler's input contract, implements ingestion and a persistent Retriever, adds a reproducible 15-question evaluation, documents setup and estimated model cost, and tests the integrated path.

## Existing project context

- `content.models.PageDocument`, `PageSection`, and `Chunk` are the shared immutable content records.
- `content.chunking.chunk_document` already splits sections at sentence boundaries, preserves title/heading/source metadata, and creates deterministic chunk IDs. Its current defaults are 180 target tokens and 30 overlap tokens.
- `content.embeddings.Embedder` lazily loads and reuses a Sentence Transformers model and normalizes vectors. It currently exposes a general text-embedding method.
- `content.retrieval.Retriever` and `RetrievedChunk` define the application boundary. Scores are finite normalized floats in `[0, 1]`, higher meaning more relevant.
- `content.rag.RAGService` enforces the configured relevance threshold, untrusted-input policy, verified citations, answer grounding, and streaming. The new Retriever will plug into this interface without changing the RAG contract.
- `app.source_urls.is_trusted_source_url` owns the citation URL allowlist. The current default local app remains unavailable until concrete dependencies are composed.
- The widget, demo page, FastAPI routes, Gemini-compatible LLM interface, and greeting handling already exist and are not being redesigned here.
- The repository contains Scrapy implementation files but no exported scraped-data artifact. The ingestion format below is therefore a contract for scraper output, not a claim about current spider output.

## Architecture

```text
Scrapy JSONL snapshot
  -> validate and normalize page records
  -> split sections into stable chunks
  -> locally embed document batches
  -> upsert into persistent Chroma collection
  -> embed visitor question locally
  -> query cosine index and normalize relevance scores
  -> existing RAGService threshold, grounding, and citations
  -> existing LLMProvider and FastAPI response/stream
```

The Chroma adapter implements the existing `Retriever` protocol. Chroma does not own embedding generation in this architecture: the existing `Embedder` creates both passage and query vectors and those vectors are supplied explicitly to Chroma. This keeps model selection and normalization in one replaceable local component.

Chroma's local persistent client stores vectors, document text, and metadata and exposes collection upsert, query, get, and delete operations. The collection uses cosine distance. The adapter maps distance to the RAG contract using `max(0.0, min(1.0, 1.0 - distance))`. This preserves the intuitive interpretation that a better cosine match receives a higher score; threshold calibration is checked against the controlled evaluation set.

Because the Chroma client and local model interfaces are synchronous, the asynchronous Retriever adapter runs embedding and Chroma query work outside FastAPI's event loop. Indexing remains a synchronous CLI operation.

## Scraper document contract

The ingestion input is UTF-8 JSON Lines: one complete JSON object per scraped page. Version 1 has this shape:

```json
{
  "schema_version": 1,
  "title": "Clockwrk Services",
  "original_url": "https://clockwrk.io/services",
  "canonical_url": "https://clockwrk.io/services",
  "fetched_at": "2026-12-19T12:00:00Z",
  "content_hash": "b4bf288697d6f3c7996984bc9eeba826daf9c3efc581841bbd750f426a80d772",
  "sections": [
    {
      "heading": "Websites",
      "text": "Marketing sites designed and built...",
      "source_url": "https://clockwrk.io/services"
    }
  ]
}
```

Each section retains its own heading, readable text, and citation URL. The contract maps directly to the existing `PageDocument` and `PageSection` models, with `schema_version` used by the ingestion validator. Timestamps must be ISO 8601 with a timezone. `content_hash` is the lowercase SHA-256 hex digest of UTF-8 `json.dumps` for the normalized object `{canonical_url, title, sections}`, using `ensure_ascii=False`, `sort_keys=True`, and `separators=(",", ":")`; each section hash entry has `heading`, `text`, and `source_url`. The importer recomputes and verifies the digest after normalization. It rejects unsupported schema versions, empty required text, invalid timestamps, malformed or mismatched hashes, untrusted source URLs, and invalid records with file and line information. A malformed page is not silently indexed.

Normalization applies Unicode NFC, trims leading/trailing whitespace, and collapses runs of horizontal whitespace while retaining blank lines as paragraph boundaries. The importer consumes text, not HTML; HTML extraction remains the Scrapy pipeline's responsibility.

## Chunking and embeddings

Chunk target and overlap become validated settings, with initial defaults of 180 tokens and 30 tokens respectively. This keeps each retrieval passage focused while carrying a small tail of prior context into the next passage. Heading text is included within the same token budget. Existing deterministic chunk identity and page provenance are retained.

`Embedder` continues to load and cache a local Sentence Transformers model and normalize finite, nonzero vectors. It gains explicit document and query encoding methods. It uses `encode_document` and `encode_query` where exposed by the model and falls back to the existing `encode` interface for compatible injected test models. Batch sizes are configurable for both embedding and index writes. Empty inputs skip model loading; missing packages, model-loading failures, malformed vectors, and batch length mismatches produce clear errors.

The default model remains `sentence-transformers/all-MiniLM-L6-v2`. Local inference avoids a hosted embedding API bill; CPU time, electricity, and local disk use are outside the API cost estimate.

## Chroma collection and index lifecycle

- Use `chromadb.PersistentClient` with configurable local path and collection name.
- Configure the collection for cosine distance and use externally generated embeddings.
- Store each stable `chunk_id` as the Chroma ID, chunk text as the document, and scalar metadata for canonical/original source URL, page title, section heading, chunk index, and page content hash.
- Index in configurable batches and use upsert so repeating an unchanged snapshot is safe.
- On a changed page, generate and validate its new chunks/vectors, upsert them, then delete obsolete chunk IDs for that page.
- For full snapshot reconciliation, validate and prepare the whole snapshot before writes, upsert all current records, and then delete stored IDs absent from the snapshot. If validation or embedding fails before writes, the existing collection is left intact. If a storage write fails during reconciliation, previously stored records are not proactively deleted.
- `--rebuild` runs the same full-snapshot reconciliation after preparing new records; it does not clear the live collection before records are validated and embedded.
- Removing a source page from a complete snapshot removes its obsolete chunks after current records have been upserted. Partial snapshots require a separate upsert-only mode that never removes missing pages.
- Query requests are bounded by configured top-k, return stored source metadata and documents, and convert cosine distances to `[0, 1]` scores. The existing RAG layer applies `RETRIEVAL_RELEVANCE_THRESHOLD` and the trusted-source check before generation.

## Runtime configuration and commands

Add settings and a committed `.env.example` for:

- Chroma persistence directory and collection name.
- Chunk target and overlap token counts.
- Embedding and index batch sizes.
- The existing embedding model, retrieval threshold/top-k/context, and Gemini provider settings.

The local `.env` remains ignored and is never overwritten. The example file contains placeholders only. A blank `GEMINI_API_KEY` is treated as unset so copying the template cannot accidentally activate a client with a fake key.

Provide CLI commands with the following behavior:

```bash
python -m content.ingest --input data/scraped/clockwrk.jsonl
python -m content.ingest --input data/scraped/clockwrk.jsonl --rebuild
```

The input file defaults to a complete site snapshot: ingestion upserts its records and reconciles stale records. `--upsert-only` supports partial snapshots and never removes missing pages. `--rebuild` explicitly forces all included documents to be rechunked and re-embedded before full reconciliation. The CLI prints page/chunk counts, updated and removed counts, and validation failures without printing secrets or full page text.

## Evaluation dataset and runner

Add exactly 15 versioned questions to a controlled evaluation dataset. Factual expectations are grounded in a dated snapshot of Clockwrk's public homepage and services page. The current public pages contain plan descriptions/pricing, process/delivery details, service catalog entries, and FAQ answers. The snapshot records the page URL and retrieval facts used by each case.

The 15 cases cover homepage, services, pricing, process, and FAQ questions, plus undocumented information, unrelated requests, and prompt-injection attempts. Each case includes an ID, question, category, expected behavior, key facts or refusal expectation, and allowed expected source URLs. Assertions check facts, refusal state, and cited sources instead of requiring exact prose.

The runner has two explicitly distinguished modes:

1. **Mocked mode:** controlled page chunks, deterministic fake embeddings/retrieval, and fake LLM. It is offline, reproducible, has no credentials requirement, and runs in CI.
2. **Live mode:** local Sentence Transformers and persistent Chroma plus the configured LLM. It requires an explicit live-mode flag and configured credentials, is not part of default tests, and reports that answers can vary by model and current corpus.

Both modes report total, passed, failed, pass percentage, and per-question expected versus actual behavior. The greeting-with-index-unavailable check remains an independent test of the existing greeting-first layer and is not counted among the 15 evaluation questions.

## Cost estimate

The README and evaluation output show an estimate using the current model's standard API price and assumed input/output token counts. For example, using 2,000 input tokens and 200 output tokens with Gemini 3.5 Flash-Lite at the currently listed standard paid rates of $0.30 and $2.50 per million tokens:

```text
(2,000 * $0.30 + 200 * $2.50) / 1,000,000 = $0.0011 per answer
```

This is an illustrative estimate, not a measured invoice. It excludes local embedding compute, disk, electricity, taxes, retries, and any usage not captured by the assumed token counts. Output rates include any billable reasoning tokens. If the selected Gemini Developer API project is eligible for its Free Tier, standard text input and output are currently listed as free; eligibility and terms can change. The README links to Google's pricing source and identifies the date/model/rates used. The current pricing page also states that Free Tier prompts/responses may be used to improve Google products; this caveat is documented alongside the estimate.

## Security and failure handling

- Scraped documents are validated as untrusted input and URLs must pass the existing trusted-source policy before they are indexed.
- Visitor and retrieved text remain untrusted under the existing RAG prompt policy; this design does not alter prompt or citation rules.
- Configuration secrets are `SecretStr` values and `.env` remains Git-ignored. `.env.example` includes no real credentials, and blank key values remain unconfigured.
- Index failures are visible to the operator with record context. They do not silently mark an incomplete index as ready.
- Retriever errors continue to map through the existing safe chat-service errors; raw Chroma or embedding errors are not returned to visitors.
- Existing source URL allowlisting and greeting bypass remain unchanged.

## Testing and validation

- Unit-test JSONL parsing, normalization, invalid input, stable chunking, embedding batching/normalization/errors, metadata conversion, cosine-score mapping, duplicate/upsert behavior, update cleanup, and stale-record reconciliation.
- Test `ChromaRetriever` with a fake collection/client and deterministic embedder to keep default tests offline.
- Add a temporary-directory integration test using real local Chroma for persistence across client recreation, similarity query, metadata roundtrip, upsert, and deletion.
- Run the exactly-15-question mocked evaluation and assert the report's counts and meaningful behavior fields.
- Keep live LLM and external API calls opt-in. Do not require live credentials in CI.
- Re-run existing API, RAG, greeting, stream, and desktop/mobile widget checks. No widget redesign is planned.
- Run Python coverage at the repository's current 90% threshold, Black, Ruff, strict mypy, JavaScript tests/lint, npm audit, and `git diff --check`.

## Documentation and records

Update README with the architecture, JSONL contract, scraper handoff, ingestion/rebuild commands, chunk/embedding behavior, Chroma settings, LLM configuration, evaluation modes, cost estimate, and known limitations. Add a short four-to-five-line technical explanation of the Clockwrk system. Add `.env.example` and confirm `.env` remains ignored. Add factual implementation and verification notes to `AI-LOG.md`.

## Out of scope and limitations

- Do not rewrite or take ownership of the Scrapy crawler; consume the versioned contract above.
- Do not replace the existing LLM client or RAG policy.
- Do not redesign the existing widget or API routes unless a concrete integration defect requires a focused fix.
- No production corpus or verified exported scraper output is currently present. Until the user provides an export conforming to schema version 1, tests use a dated, controlled public-site snapshot.
- Live retrieval quality depends on the corpus, local model behavior, and score calibration; the evaluation makes this measurable but cannot prove answers for facts absent from the indexed website.
- Local Chroma is for this project's local/persisted index. Multi-process or hosted deployment may require a server-backed Chroma deployment and separately reviewed lifecycle/backup policy.

## Reference sources checked during design

- [Clockwrk homepage](https://clockwrk.io/) — plans, process, and current FAQ content.
- [Clockwrk services](https://clockwrk.io/services) — service catalog and request estimates.
- [Chroma documentation](https://docs.trychroma.com/docs/overview/introduction) and [Python collection API](https://docs.trychroma.com/reference/py-collection) — persistence, metadata, querying, upsert, and delete interfaces.
- [Sentence Transformers model API](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html) — query/document encoding and batch behavior.
- [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing) — current free and paid standard pricing terms checked on 2026-12-19.
