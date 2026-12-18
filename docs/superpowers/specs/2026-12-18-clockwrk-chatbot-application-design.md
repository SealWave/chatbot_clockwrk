# Clockwrk Chatbot Application and Frontend Design

Date: 2026-12-18  
Status: Design sections approved in conversation; written spec awaiting user review.

## Goal

Complete the application layer for the Clockwrk chatbot: FastAPI endpoints, a polished chat interface, an embeddable vanilla JavaScript widget, a local demo page, tests, and setup documentation. Keep the chat service replaceable so the RAG engine and LLM client can be connected later.

## Existing project context

The repository currently contains `app/routes.py`, `app/schemas.py`, and `app/source_urls.py`. The route and schema modules already describe health, chat, Server-Sent Events, and trusted Clockwrk source URLs. The routes import `app.llm`, `app.rag`, and `app.vector_store`, which are not present in the current repository. There is no repository README, frontend, dependency manifest, or test suite. No repository `AGENTS.md` was present at the inspected root or parent locations. The user separately supplied a trial prompt that requests factual work tracking in `AI-LOG.md` and explicitly asked for that log to be kept up to date.

## Scope

Included:

- Environment-backed FastAPI settings, local CORS allowlisting, app creation, and the health/chat/stream endpoints.
- A chat-service interface that short-circuits greetings before any knowledge lookup and can later delegate other questions to a RAG implementation.
- A vanilla JavaScript widget using Shadow DOM, shared by the local demo and third-party script-tag installs.
- Responsive chat interactions, streaming, error handling, and validated source links.
- Automated API and frontend communication checks, README setup instructions, and factual `AI-LOG.md` updates.

Deferred:

- RAG retrieval/index implementation, chunking, embedding generation, LLM provider client, source corpus ingestion, and production credentials. The user selected application-layer-only scope and will provide the RAG engine and LLM client for integration later.

## Approaches considered

1. **One vanilla widget shared by the demo and embeds (selected).** No frontend build tool is required, and the demo exercises the exact client shipped to integrators.
2. **A separate SPA plus an embed widget.** This supports a larger standalone application, but creates duplicated chat behavior and requires a frontend dependency/build toolchain.
3. **Server-rendered demo plus a separate widget.** This keeps page rendering simple but allows the demo and embedded client to drift.

## Backend architecture

- Keep FastAPI route handlers focused on HTTP concerns. Reuse the existing Pydantic request/response/event schemas and the Clockwrk source URL allowlist.
- Add environment-backed settings and construct the app through an app factory that accepts settings and a chat service, so tests can inject fakes.
- Define a `ChatService` interface for single responses and asynchronous response events. The service recognizes greetings such as “Hi”, “Hello”, and “Good morning” before calling any knowledge component. Greeting responses are friendly and do not depend on provider or index readiness.
- Route non-greeting questions to a replaceable knowledge provider. Until the RAG/LLM implementation is supplied, the default provider reports a clear unavailable error and health reports degraded readiness.
- Preserve JSON response models for `/api/health` and `/api/chat`. Stream `/api/chat/stream` as SSE events using the existing `delta`, `sources`, `done`, and `error` event vocabulary.
- Map invalid requests to FastAPI/Pydantic validation responses, unavailable knowledge to 503, and provider failures to safe client-facing messages. Do not include secrets or provider internals in error responses.
- Default CORS to explicit local development origins only, with no wildcard and no credentials. Keep configuration capable of accepting explicitly listed origins when the app is deployed.

## Widget and demo

- Serve a single vanilla JavaScript widget at `/widget.js`. It attaches its UI to a Shadow DOM root so host-page styles do not alter the widget.
- Read the API base URL from the script tag's `data-api-url` attribute; when omitted, use the origin of the widget script URL.
- Include a fixed floating launcher and expandable rounded panel using Clockwrk black, white, and lime green. The panel contains a welcome message, conversation, input, send control, loading/error states, progressive response text, and source links.
- Use responsive dimensions for desktop and mobile, keyboard-accessible controls, accessible live announcements, safe text insertion for generated content, and URL validation before rendering source anchors.
- Render the local demo page as a plain gray website with the visible text “website here”; load the shared widget from that page.

## Test and documentation plan

- Use pytest and FastAPI's test client with injected fakes. Cover healthy/degraded health, greeting bypass when knowledge is unavailable, normal chat service errors, validation for blank/oversized/extra fields, source URL validation, SSE event framing, local CORS behavior, and static widget/demo serving.
- Verify the browser widget sends requests to the configured API and handles success, streaming, and unavailable responses against the local API.
- Document Python setup, environment variables, local server startup, demo URL, widget script tag, and the `data-api-url` override in the README.
- Keep `AI-LOG.md` factual about user requests, assistant-created work, user decisions, bugs, and what was or was not checked. Do not create `AI-REPORT.md` unless the user asks for a “final report”.

## Acceptance criteria

- The three requested API routes have documented, validated request/response behavior.
- Greetings work when the knowledge provider is unavailable; ordinary questions fail with an actionable and safe unavailable response until RAG is connected.
- The widget can be embedded with the requested script tag, isolates its styles, and can target a configured API URL.
- The local demo is a blank gray host page labeled “website here” with the widget active.
- Requested API, validation, streaming, and frontend communication behavior has automated or browser-level verification.
- README setup steps and AI log are current.
