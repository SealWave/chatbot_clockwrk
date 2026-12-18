# Clockwrk Chatbot Application

FastAPI application layer and embeddable vanilla JavaScript chat widget. The
service handles greetings now and exposes a replaceable interface for the RAG
engine and LLM client that will be supplied separately.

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

Install JavaScript development dependencies for widget tests and linting:

```bash
npm ci
```

The API reads configuration from environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `CORS_ORIGINS` | `[]` | JSON array of explicitly allowed HTTP(S) origins. Localhost origins are allowed for development. |
| `RETRIEVAL_TOP_K` | `5` | Positive retrieval result limit, from 1 to 20. |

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
- Other questions report that the knowledge service is unavailable until the
  RAG engine and LLM client are connected.

Implement the `KnowledgeProvider` protocol in `app/chat_service.py` and pass it
to `GreetingFirstChatService` to connect the future retrieval and model clients.
The routes communicate only with the `ChatService` interface.

## Checks

```bash
.venv/bin/pytest --cov=app --cov-report=term-missing --cov-fail-under=90
npm test
npm run test:coverage
npm run lint
.venv/bin/black --check app tests
.venv/bin/ruff check app tests
.venv/bin/mypy app
npm audit
```

The browser check starts a local FastAPI server and exercises the widget in
Chromium. If the Playwright-managed browser is unavailable but system Chromium
is installed, the check can use that binary.
