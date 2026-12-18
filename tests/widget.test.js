import { TextDecoder, TextEncoder } from "node:util";
import { jest } from "@jest/globals";

const SAFE_SOURCE = {
  url: "https://clockwrk.io/services#pricing",
  page_title: "Clockwrk services",
  section_heading: "Pricing",
};
let root;

function sse(event, data) {
  return `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;
}

function streamingResponse(chunks) {
  const encoder = new TextEncoder();
  const queue = chunks.map((chunk) => encoder.encode(chunk));
  return {
    ok: true,
    body: {
      getReader() {
        return {
          async read() {
            return queue.length
              ? { done: false, value: queue.shift() }
              : { done: true, value: undefined };
          },
        };
      },
    },
  };
}

async function waitFor(predicate) {
  for (let attempt = 0; attempt < 30; attempt += 1) {
    if (predicate()) return;
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
  throw new Error("Timed out waiting for widget state.");
}

function openPanel() {
  root.querySelector('[aria-label="Open Clockwrk chat"]').click();
}

function enterQuestion(question) {
  const input = root.querySelector("textarea");
  input.value = question;
  input.dispatchEvent(new Event("input", { bubbles: true }));
  root.querySelector("form").dispatchEvent(
    new Event("submit", { bubbles: true, cancelable: true }),
  );
}

beforeAll(async () => {
  document.body.innerHTML = "";
  const script = document.createElement("script");
  script.src = "http://localhost:8000/widget.js";
  script.setAttribute("data-api-url", "https://api.example.test/v1/");
  document.body.append(script);
  Object.defineProperty(document, "currentScript", {
    configurable: true,
    value: script,
  });
  Object.defineProperty(window, "fetch", {
    configurable: true,
    writable: true,
    value: jest.fn(),
  });
  Object.defineProperty(window, "TextDecoder", {
    configurable: true,
    value: TextDecoder,
  });
  await import("../app/static/widget.js");
  root = document.querySelector("[data-clockwrk-host]")?.shadowRoot;
});

beforeEach(() => {
  window.fetch.mockReset();
});

test("mounts an isolated widget and opens its accessible panel", () => {
  expect(root).not.toBeNull();
  expect(root.querySelector('[role="dialog"]').hidden).toBe(true);
  openPanel();
  expect(root.querySelector('[role="dialog"]').hidden).toBe(false);
  expect(root.querySelector('[aria-label="Close chat"]')).not.toBeNull();
  expect(root.querySelector('[aria-live="polite"]')).not.toBeNull();
  root.querySelector('[aria-label="Close chat"]').click();
  expect(root.querySelector('[role="dialog"]').hidden).toBe(true);
});

test("uses the configured API base and progressively renders streamed text and trusted sources", async () => {
  const responseText = [
    ": stream heartbeat\n\nnot-a-field\n\n",
    'event: delta\ndata: {"event":"delta","text":"Clockwrk "}\n',
    '\r\ndata: {"event":"delta","text":"helps teams."}\r\n\r\n',
    `${sse("sources", { event: "sources", sources: [SAFE_SOURCE] })}`,
    `${sse("sources", {
      event: "sources",
      sources: [
        { ...SAFE_SOURCE, url: "https://evil.example/" },
        { ...SAFE_SOURCE, url: "not a url" },
        null,
        { url: 4 },
        { url: "https://clockwrk.io/", page_title: "", section_heading: "" },
      ],
    })}`,
    `${sse("sources", { event: "sources", sources: null })}`,
    `${sse("done", { event: "done" })}`,
  ];
  window.fetch.mockResolvedValue(streamingResponse(responseText));
  openPanel();
  enterQuestion("What does Clockwrk do?");

  await waitFor(() =>
    root
      .querySelector('[data-role="assistant-message"] .message-text')
      ?.textContent.includes("teams."),
  );

  expect(window.fetch).toHaveBeenCalledWith(
    "https://api.example.test/v1/api/chat/stream",
    expect.objectContaining({ method: "POST" }),
  );
  expect(
    root.querySelector('[data-role="assistant-message"] .message-text').textContent,
  ).toBe("Clockwrk helps teams.");
  expect(root.querySelectorAll("a[data-source-link]")).toHaveLength(2);
  expect(root.querySelector("a[data-source-link]").href).toBe(SAFE_SOURCE.url);
  expect(root.querySelectorAll("a[data-source-link]")[1].textContent).toBe(
    "Clockwrk source",
  );
  expect(root.querySelector("textarea").disabled).toBe(false);
});

test("inserts visitor content as text and displays a retryable HTTP error", async () => {
  window.fetch
    .mockResolvedValueOnce({
      ok: false,
      status: 503,
      async json() {
        return { detail: "The Clockwrk knowledge service is not configured." };
      },
    })
    .mockResolvedValueOnce(
      streamingResponse([
        sse("delta", { event: "delta", text: "Recovered" }),
        sse("done", { event: "done" }),
      ]),
    );
  openPanel();
  const injected = '<img src=x onerror="alert(1)">';
  enterQuestion(injected);

  await waitFor(() => root.querySelector("[data-role=retry]"));

  expect(
    root.querySelectorAll('[data-role="user-message"]')[1].textContent,
  ).toBe(injected);
  expect(root.querySelector("img")).toBeNull();
  expect(root.querySelector('[role="alert"]').textContent).toContain(
    "knowledge service is not configured",
  );
  expect(root.querySelector("[data-role=retry]").disabled).toBe(false);
  root.querySelector("[data-role=retry]").click();
  await waitFor(() =>
    Array.from(
      root.querySelectorAll('[data-role="assistant-message"] .message-text'),
    ).at(-1)?.textContent.includes("Recovered"),
  );
  expect(root.querySelectorAll('[data-role="user-message"]')).toHaveLength(2);
});

test("streams greeting text and supports closing with Escape", async () => {
  window.fetch.mockResolvedValue(
    streamingResponse([
      sse("delta", {
        event: "delta",
        text: "Hi there! I'm the Clockwrk assistant.",
      }),
      sse("done", { event: "done" }),
    ]),
  );
  openPanel();
  enterQuestion("Good morning");

  await waitFor(() =>
    Array.from(
      root.querySelectorAll('[data-role="assistant-message"] .message-text'),
    ).at(-1)?.textContent.includes("Clockwrk assistant"),
  );

  expect(window.fetch).toHaveBeenCalledWith(
    "https://api.example.test/v1/api/chat/stream",
    expect.any(Object),
  );
  window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
  expect(root.querySelector('[role="dialog"]').hidden).toBe(true);
});

test("shows a safe network error and retries the last question", async () => {
  window.fetch
    .mockRejectedValueOnce(new TypeError("private network detail"))
    .mockResolvedValueOnce(
      streamingResponse([
        sse("delta", { event: "delta", text: "Recovered again" }),
        sse("done", { event: "done" }),
      ]),
    );
  openPanel();
  enterQuestion("Retry this question");

  await waitFor(() => root.querySelector("[data-role=retry]"));
  expect(root.querySelector('[role="alert"]').textContent).toContain(
    "could not be completed",
  );
  expect(root.querySelector('[role="alert"]').textContent).not.toContain(
    "private network detail",
  );

  root.querySelector("[data-role=retry]").click();
  await waitFor(() =>
    Array.from(
      root.querySelectorAll('[data-role="assistant-message"] .message-text'),
    ).at(-1)?.textContent.includes("Recovered again"),
  );
  expect(window.fetch).toHaveBeenCalledTimes(2);
  expect(root.querySelectorAll('[data-role="user-message"]')).toHaveLength(4);
});

test("turns malformed SSE payloads into a generic retry state", async () => {
  window.fetch.mockResolvedValue(
    streamingResponse(["event: delta\ndata: {broken json}\n\n"]),
  );
  openPanel();
  enterQuestion("Malformed event check");
  await waitFor(() => root.querySelector("[data-role=retry]"));
  expect(root.querySelector('[role="alert"]').textContent).toContain(
    "response could not be completed",
  );
});

test("handles a final SSE frame without a trailing blank line", async () => {
  window.fetch.mockResolvedValue(
    streamingResponse([
      'data: {"event":"delta","text":"final chunk"}',
    ]),
  );
  openPanel();
  enterQuestion("Read the final frame");
  await waitFor(() =>
    Array.from(
      root.querySelectorAll('[data-role="assistant-message"] .message-text'),
    ).at(-1)?.textContent.includes("final chunk"),
  );
});

test("renders server stream errors with the approved safe message", async () => {
  window.fetch.mockResolvedValue(
    streamingResponse([
      sse("error", {
        event: "error",
        message: "The model provider timed out. Please try again.",
      }),
    ]),
  );
  openPanel();
  enterQuestion("Show stream error");
  await waitFor(() => root.querySelector("[data-role=retry]"));
  expect(root.querySelector('[role="alert"]').textContent).toContain(
    "The model provider timed out",
  );
});

test("handles missing response bodies and malformed error JSON safely", async () => {
  window.fetch
    .mockResolvedValueOnce({ ok: true, body: null })
    .mockResolvedValueOnce({
      ok: false,
      status: 502,
      async json() {
        throw new Error("private body parse error");
      },
    });
  openPanel();
  enterQuestion("Missing response body");
  await waitFor(() => root.querySelector("[data-role=retry]"));
  expect(root.querySelector('[role="alert"]').textContent).toContain(
    "response could not be completed",
  );
  enterQuestion("Malformed error response");
  await waitFor(() =>
    root.querySelector('[role="alert"]').textContent.includes("response could not be completed"),
  );
});

test("uses Enter to submit, keeps Shift+Enter available, and cancels on close", async () => {
  window.fetch.mockImplementationOnce((_url, options) =>
    new Promise((_resolve, reject) => {
      options.signal.addEventListener("abort", () => {
        reject(Object.assign(new Error("request aborted"), { name: "AbortError" }));
      });
    }),
  );
  openPanel();
  const input = root.querySelector("textarea");
  input.value = "Abort this request";
  input.dispatchEvent(new Event("input", { bubbles: true }));
  input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", shiftKey: true, bubbles: true }));
  expect(window.fetch).not.toHaveBeenCalled();
  input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }));
  await waitFor(() => window.fetch.mock.calls.length === 1);
  root.querySelector('[aria-label="Close chat"]').click();
  await waitFor(() => !input.disabled);
  expect(root.querySelector("[data-role=retry]")).toBeNull();
  expect(root.querySelector('[role="dialog"]').hidden).toBe(true);
});
