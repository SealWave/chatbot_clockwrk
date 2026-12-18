import { TextDecoder } from "node:util";
import { jest } from "@jest/globals";

let root;

beforeAll(async () => {
  document.body.innerHTML = "";
  const script = document.createElement("script");
  script.src = "https://cdn.example.test/widget.js";
  script.setAttribute("data-clockwrk-widget", "");
  script.setAttribute("data-api-url", "http://[");
  document.body.append(script);
  Object.defineProperty(document, "currentScript", {
    configurable: true,
    value: null,
  });
  Object.defineProperty(window, "fetch", {
    configurable: true,
    writable: true,
    value: jest.fn().mockResolvedValue({
      ok: true,
      body: {
        getReader() {
          return { async read() { return { done: true, value: undefined }; } };
        },
      },
    }),
  });
  Object.defineProperty(window, "TextDecoder", {
    configurable: true,
    value: TextDecoder,
  });
  await import("../app/static/widget.js");
  root = document.querySelector("[data-clockwrk-host]")?.shadowRoot;
});

test("mounts from the marked script when currentScript is unavailable", () => {
  expect(root).not.toBeNull();
  root.querySelector('[aria-label="Open Clockwrk chat"]').click();
  expect(root.querySelector('[role="dialog"]').hidden).toBe(false);
});

test("falls back to the script origin for invalid API configuration and removes empty replies", async () => {
  root.querySelector("textarea").value = "Show empty reply handling";
  root.querySelector("form").dispatchEvent(
    new Event("submit", { bubbles: true, cancelable: true }),
  );
  for (let attempt = 0; attempt < 20 && window.fetch.mock.calls.length === 0; attempt += 1) {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
  expect(window.fetch).toHaveBeenCalledWith(
    "https://cdn.example.test/api/chat/stream",
    expect.any(Object),
  );
  for (let attempt = 0; attempt < 20 && root.querySelector('[data-role="assistant-message"]'); attempt += 1) {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
  expect(root.querySelector('[data-role="assistant-message"]')).toBeNull();
});
