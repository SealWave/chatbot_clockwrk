(() => {
  "use strict";

  const hostSelector = "[data-clockwrk-host]";
  const script =
    document.currentScript ||
    document.querySelector('script[data-clockwrk-widget]') ||
    [...document.scripts].find((item) => /\/widget\.js(?:[?#]|$)/.test(item.src));

  if (!script || document.querySelector(hostSelector)) return;

  const SAFE_ERRORS = new Set([
    "The Clockwrk knowledge service is not configured.",
    "The model provider timed out. Please try again.",
    "The model provider could not complete the request.",
  ]);
  const GENERIC_ERROR = "The response could not be completed. Please try again.";
  const MISSING_INFORMATION_TEXT =
    "I couldn't find that information on the clockwrk website. You can book a free call with our team to discuss this.";
  const CONTACT_URL = "https://clockwrk.io/book-a-call";
  const WELCOME_TEXT =
    "Hi, I’m the Clockwrk assistant. What would you like to know? Try asking: What services do you offer? What are your plans and pricing? How does Clockwrk work? How quickly do requests take? Can I pause or cancel?";

  function resolveApiBase() {
    const scriptUrl = new URL(script.src, document.baseURI);
    const configured = script.getAttribute("data-api-url");
    if (!configured) return scriptUrl.origin;
    try {
      return new URL(configured, scriptUrl.href).href.replace(/\/+$/, "");
    } catch {
      return scriptUrl.origin;
    }
  }

  const apiBase = resolveApiBase();
  const host = document.createElement("div");
  host.setAttribute("data-clockwrk-host", "");
  (document.body || document.documentElement).append(host);
  const shadow = host.attachShadow({ mode: "open" });

  const style = document.createElement("style");
  style.textContent = `
    :host {
      all: initial;
      color-scheme: light;
      position: fixed;
      z-index: 2147483000;
      right: 24px;
      bottom: 24px;
      width: 0;
      height: 0;
      font-family: Geist, "IBM Plex Sans", ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      font-size: 14px;
      line-height: 1.45;
      -webkit-font-smoothing: antialiased;
      text-rendering: optimizeLegibility;
    }
    *, *::before, *::after { box-sizing: border-box; }
    button, textarea { font: inherit; }
    button { -webkit-tap-highlight-color: transparent; }
    .launcher {
      position: fixed;
      right: 24px;
      bottom: 24px;
      display: grid;
      width: 62px;
      height: 62px;
      place-items: center;
      border: 1px solid #10110f;
      border-radius: 20px;
      background: #11120f;
      color: #c8f169;
      box-shadow: 0 8px 26px rgba(23, 31, 12, .24);
      cursor: pointer;
      font-size: 17px;
      font-weight: 760;
      letter-spacing: -.08em;
      transition: transform 160ms ease, background-color 160ms ease;
    }
    .launcher:hover { transform: translateY(-2px); background: #24261f; }
    .launcher:active { transform: scale(.97); }
    .panel {
      position: fixed;
      right: 24px;
      bottom: 100px;
      display: grid;
      grid-template-rows: auto minmax(0, 1fr) auto auto;
      width: min(390px, calc(100vw - 32px));
      height: min(610px, calc(100dvh - 132px));
      min-height: 360px;
      overflow: hidden;
      border: 1px solid rgba(18, 20, 15, .1);
      border-radius: 24px;
      background: #f4f5f2;
      box-shadow: 0 18px 56px rgba(26, 32, 19, .2), 0 2px 8px rgba(26, 32, 19, .08);
      opacity: 1;
      transform: translateY(0) scale(1);
      transform-origin: bottom right;
      transition: opacity 170ms ease, transform 170ms ease;
    }
    .panel[hidden] {
      display: grid;
      visibility: hidden;
      pointer-events: none;
      opacity: 0;
      transform: translateY(10px) scale(.985);
    }
    .topbar {
      display: flex;
      min-height: 76px;
      align-items: center;
      justify-content: space-between;
      padding: 15px 17px 15px 19px;
      background: #11120f;
      color: #fff;
    }
    .brand { display: flex; align-items: center; gap: 11px; min-width: 0; }
    .brand-mark {
      display: grid;
      width: 37px;
      height: 37px;
      flex: 0 0 auto;
      place-items: center;
      border-radius: 13px;
      background: #c8f169;
      color: #15170f;
      font-size: 12px;
      font-weight: 800;
      letter-spacing: -.07em;
    }
    .brand-copy { display: grid; gap: 1px; }
    .brand-title { color: #fff; font-size: 14px; font-weight: 680; letter-spacing: -.02em; }
    .brand-subtitle { color: #b8b9b2; font-size: 11px; }
    .icon-button {
      display: grid;
      width: 38px;
      height: 38px;
      flex: 0 0 auto;
      place-items: center;
      border: 1px solid rgba(255,255,255,.16);
      border-radius: 13px;
      background: transparent;
      color: #fff;
      cursor: pointer;
      font-size: 23px;
      line-height: 1;
      transition: background-color 140ms ease, transform 140ms ease;
    }
    .icon-button:hover { background: rgba(255,255,255,.1); }
    .icon-button:active { transform: scale(.96); }
    .messages {
      display: flex;
      min-height: 0;
      flex-direction: column;
      gap: 14px;
      overflow: auto;
      padding: 21px 17px 18px;
      overscroll-behavior: contain;
      scrollbar-color: #c5c9bf transparent;
      scrollbar-width: thin;
    }
    .welcome {
      display: grid;
      grid-template-columns: 28px minmax(0, 1fr);
      align-items: start;
      gap: 9px;
      margin-bottom: 1px;
    }
    .welcome-mark {
      display: grid;
      width: 27px;
      height: 27px;
      place-items: center;
      border: 1px solid #b1d75b;
      border-radius: 10px;
      background: #d9f59b;
      color: #18200c;
      font-size: 9px;
      font-weight: 800;
      letter-spacing: -.06em;
    }
    .welcome-copy { max-width: 275px; padding-top: 2px; color: #41443e; font-size: 13px; }
    .message {
      max-width: 88%;
      border: 1px solid #e4e6e0;
      border-radius: 17px;
      padding: 11px 13px;
      color: #252720;
      overflow-wrap: anywhere;
      white-space: pre-wrap;
    }
    .message.assistant {
      align-self: flex-start;
      border-top-left-radius: 6px;
      background: #fff;
      box-shadow: 0 2px 6px rgba(29, 34, 23, .035);
    }
    .message.visitor {
      align-self: flex-end;
      border-color: #171914;
      border-top-right-radius: 6px;
      background: #171914;
      color: #fff;
    }
    .message-text { margin: 0; font-size: 13px; line-height: 1.55; }
    .typing {
      display: flex;
      width: 38px;
      height: 20px;
      align-items: center;
      justify-content: center;
      gap: 4px;
    }
    .typing i {
      width: 4px;
      height: 4px;
      border-radius: 50%;
      background: #65695e;
      animation: pulse 900ms ease-in-out infinite alternate;
    }
    .typing i:nth-child(2) { animation-delay: 140ms; }
    .typing i:nth-child(3) { animation-delay: 280ms; }
    @keyframes pulse { to { opacity: .25; transform: translateY(-2px); } }
    .sources {
      display: flex;
      flex-wrap: wrap;
      gap: 7px;
      margin-top: 9px;
    }
    .source-link {
      display: inline-grid;
      gap: 1px;
      max-width: 100%;
      border: 1px solid #e5e8df;
      border-radius: 11px;
      padding: 7px 9px;
      background: #f8faf5;
      color: #31352b;
      text-decoration: none;
    }
    .source-link:hover { border-color: #a1c451; background: #f2f8e7; }
    .source-title { overflow: hidden; font-size: 11px; font-weight: 650; text-overflow: ellipsis; white-space: nowrap; }
    .source-section { color: #666b60; font-size: 10px; }
    .error-box {
      margin: 0 16px 10px;
      border: 1px solid #d4b7a7;
      border-radius: 13px;
      padding: 10px 12px;
      background: #fff8f4;
      color: #512e20;
      font-size: 12px;
    }
    .error-row { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
    .error-text { min-width: 0; }
    .retry {
      flex: 0 0 auto;
      border: 0;
      border-radius: 9px;
      padding: 6px 9px;
      background: #e9c9b8;
      color: #3d2419;
      cursor: pointer;
      font-size: 11px;
      font-weight: 650;
    }
    .retry:hover { background: #dfb69f; }
    .composer {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 43px;
      align-items: end;
      gap: 9px;
      padding: 13px 15px max(14px, env(safe-area-inset-bottom));
      border-top: 1px solid #e4e6e0;
      background: #fff;
    }
    .input-wrap {
      display: flex;
      min-width: 0;
      align-items: end;
      border: 1px solid #dfe2da;
      border-radius: 15px;
      background: #fff;
      transition: border-color 140ms ease, box-shadow 140ms ease;
    }
    .input-wrap:focus-within { border-color: #8aaa42; box-shadow: 0 0 0 3px rgba(200, 241, 105, .3); }
    textarea {
      display: block;
      width: 100%;
      min-width: 0;
      min-height: 43px;
      max-height: 110px;
      resize: none;
      overflow: auto;
      border: 0;
      outline: 0;
      border-radius: 15px;
      padding: 12px 12px 10px;
      background: transparent;
      color: #1e211a;
      font-size: 13px;
      line-height: 1.45;
    }
    textarea::placeholder { color: #71766b; opacity: 1; }
    textarea:disabled { cursor: wait; opacity: .68; }
    .send {
      display: grid;
      width: 43px;
      height: 43px;
      place-items: center;
      border: 0;
      border-radius: 14px;
      background: #c8f169;
      color: #171a11;
      cursor: pointer;
      font-size: 19px;
      font-weight: 700;
      transition: transform 130ms ease, background-color 130ms ease;
    }
    .send:hover:not(:disabled) { background: #b9e657; transform: translateY(-1px); }
    .send:active:not(:disabled) { transform: scale(.96); }
    .send:disabled { cursor: not-allowed; opacity: .55; }
    button:focus-visible, a:focus-visible, textarea:focus-visible {
      outline: 3px solid #83a938;
      outline-offset: 3px;
    }
    .sr-only {
      position: absolute;
      width: 1px;
      height: 1px;
      overflow: hidden;
      clip: rect(0, 0, 0, 0);
      white-space: nowrap;
      clip-path: inset(50%);
    }
    @media (max-width: 520px) {
      :host { inset: 0; width: auto; height: auto; }
      .launcher { right: 16px; bottom: max(16px, env(safe-area-inset-bottom)); }
      .panel {
        inset: max(10px, env(safe-area-inset-top)) 10px max(88px, calc(env(safe-area-inset-bottom) + 80px));
        width: auto;
        height: auto;
        min-height: 0;
        border-radius: 21px;
      }
      .panel[hidden] { transform: translateY(8px) scale(.99); }
      .messages { padding: 18px 14px; }
      .composer { padding-right: 13px; padding-left: 13px; }
    }
    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after { scroll-behavior: auto !important; animation-duration: .01ms !important; animation-iteration-count: 1 !important; transition-duration: .01ms !important; }
    }
  `;

  const shell = document.createElement("div");
  shell.innerHTML = `
    <button class="launcher" type="button" aria-label="Open Clockwrk chat" aria-expanded="false" aria-controls="cw-dialog">cw</button>
    <section class="panel" id="cw-dialog" role="dialog" aria-label="Clockwrk chat" aria-modal="false" hidden>
      <header class="topbar">
        <div class="brand">
          <span class="brand-mark" aria-hidden="true">cw</span>
          <div class="brand-copy">
            <span class="brand-title">Clockwrk</span>
            <span class="brand-subtitle">Assistant</span>
          </div>
        </div>
        <button class="icon-button" type="button" aria-label="Close chat">×</button>
      </header>
      <div class="messages" role="log" aria-live="polite" aria-relevant="additions text" tabindex="0">
        <div class="welcome">
          <span class="welcome-mark" aria-hidden="true">cw</span>
          <span class="welcome-copy"></span>
        </div>
      </div>
      <div class="error-box" role="alert" hidden></div>
      <form class="composer">
        <label class="sr-only" for="cw-input">Message</label>
        <div class="input-wrap">
          <textarea id="cw-input" name="question" rows="1" maxlength="2000" placeholder="Ask Clockwrk a question…" aria-label="Message" autocomplete="off"></textarea>
        </div>
        <button class="send" type="submit" aria-label="Send message" disabled>↑</button>
      </form>
    </section>
  `;
  shadow.append(style, shell);

  const launcher = shadow.querySelector(".launcher");
  const panel = shadow.querySelector(".panel");
  const closeButton = shadow.querySelector(".icon-button");
  const messages = shadow.querySelector(".messages");
  const welcome = shadow.querySelector(".welcome-copy");
  const errorBox = shadow.querySelector(".error-box");
  const form = shadow.querySelector(".composer");
  const input = shadow.querySelector("textarea");
  const sendButton = shadow.querySelector(".send");
  welcome.textContent = WELCOME_TEXT;

  let isLoading = false;
  let lastQuestion = "";
  let activeController = null;

  function setOpen(open) {
    panel.hidden = !open;
    launcher.setAttribute("aria-expanded", String(open));
    if (open) {
      window.requestAnimationFrame(() => input.focus());
    } else {
      activeController?.abort();
      launcher.focus();
    }
  }

  function setLoading(loading) {
    isLoading = loading;
    input.disabled = loading;
    sendButton.disabled = loading || input.value.trim().length === 0;
    sendButton.textContent = loading ? "…" : "↑";
    sendButton.setAttribute("aria-label", loading ? "Sending message" : "Send message");
  }

  function appendBubble(kind, text) {
    const bubble = document.createElement("div");
    bubble.className = `message ${kind}`;
    bubble.dataset.role = kind === "visitor" ? "user-message" : "assistant-message";
    if (kind === "visitor") {
      const paragraph = document.createElement("p");
      paragraph.className = "message-text";
      paragraph.textContent = text;
      bubble.append(paragraph);
      messages.append(bubble);
      scrollToLatest();
      return { bubble, textNode: paragraph, sources: null };
    }

    const typing = document.createElement("span");
    typing.className = "typing";
    typing.setAttribute("aria-label", "Clockwrk is responding");
    for (let count = 0; count < 3; count += 1) typing.append(document.createElement("i"));
    const paragraph = document.createElement("p");
    paragraph.className = "message-text";
    paragraph.hidden = true;
    const sourceList = document.createElement("div");
    sourceList.className = "sources";
    bubble.append(typing, paragraph, sourceList);
    messages.append(bubble);
    scrollToLatest();
    return { bubble, textNode: paragraph, typing, sources: sourceList, text };
  }

  function scrollToLatest() {
    messages.scrollTop = messages.scrollHeight;
  }

  function clearError() {
    errorBox.hidden = true;
    errorBox.replaceChildren();
  }

  function showError(message) {
    errorBox.replaceChildren();
    const row = document.createElement("div");
    row.className = "error-row";
    const copy = document.createElement("span");
    copy.className = "error-text";
    copy.textContent = message;
    const retry = document.createElement("button");
    retry.type = "button";
    retry.className = "retry";
    retry.dataset.role = "retry";
    retry.textContent = "Retry";
    retry.addEventListener("click", () => {
      if (lastQuestion && !isLoading) void sendQuestion(lastQuestion, false);
    });
    row.append(copy, retry);
    errorBox.append(row);
    errorBox.hidden = false;
  }

  function isTrustedSource(value) {
    try {
      const url = new URL(value);
      return (
        url.protocol === "https:" &&
        url.hostname === "clockwrk.io" &&
        !url.username &&
        !url.password &&
        !url.search &&
        ["", "443"].includes(url.port) &&
        ["", "/", "/services"].includes(url.pathname) &&
        ["", "process", "pricing", "faq"].includes(url.hash.slice(1))
      );
    } catch {
      return false;
    }
  }

  function addSources(message, sources) {
    if (!Array.isArray(sources) || !message.sources) return;
    for (const source of sources) {
      if (!source || typeof source.url !== "string" || !isTrustedSource(source.url)) continue;
      const anchor = document.createElement("a");
      anchor.className = "source-link";
      anchor.dataset.sourceLink = "";
      anchor.href = source.url;
      anchor.target = "_blank";
      anchor.rel = "noopener noreferrer";
      const title = document.createElement("span");
      title.className = "source-title";
      title.textContent =
        typeof source.page_title === "string" && source.page_title
          ? source.page_title
          : "Clockwrk source";
      anchor.append(title);
      if (typeof source.section_heading === "string" && source.section_heading) {
        const section = document.createElement("span");
        section.className = "source-section";
        section.textContent = source.section_heading;
        anchor.append(section);
      }
      message.sources.append(anchor);
    }
    scrollToLatest();
  }

  function appendDelta(message, text) {
    if (typeof text !== "string" || text.length === 0) return;
    message.typing.remove();
    message.textNode.hidden = false;
    message.textNode.textContent += text;
    scrollToLatest();
  }

  function addContactLink(message) {
    const link = document.createElement("a");
    link.className = "source-link contact-link";
    link.href = CONTACT_URL;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.textContent = "Contact the team";
    message.sources.append(link);
    scrollToLatest();
  }

  function processEvent(eventName, data, message) {
    const event = eventName || data.event;
    if (event === "delta") appendDelta(message, data.text);
    else if (event === "sources") addSources(message, data.sources);
    else if (event === "error") {
      const publicMessage = SAFE_ERRORS.has(data.message) ? data.message : GENERIC_ERROR;
      throw new Error(publicMessage);
    }
  }

  function parseFrame(frame) {
    let eventName = "";
    const data = [];
    for (const line of frame.split(/\r?\n/)) {
      if (line.startsWith(":")) continue;
      const separator = line.indexOf(":");
      if (separator < 0) continue;
      const field = line.slice(0, separator);
      let value = line.slice(separator + 1);
      if (value.startsWith(" ")) value = value.slice(1);
      if (field === "event") eventName = value;
      else if (field === "data") data.push(value);
    }
    if (data.length === 0) return null;
    return { eventName, payload: JSON.parse(data.join("\n")) };
  }

  /** Read SSE frames across arbitrary network chunk boundaries. */
  async function readEventStream(response, message) {
    if (!response.body || typeof response.body.getReader !== "function") {
      throw new Error(GENERIC_ERROR);
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let receivedDone = false;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let separator = /\r?\n\r?\n/.exec(buffer);
      while (separator) {
        const boundary = separator.index;
        const frame = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + separator[0].length);
        const parsed = parseFrame(frame);
        if (parsed) {
          processEvent(parsed.eventName, parsed.payload, message);
          if ((parsed.eventName || parsed.payload.event) === "done") receivedDone = true;
        }
        separator = /\r?\n\r?\n/.exec(buffer);
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) {
      const parsed = parseFrame(buffer);
      if (parsed) processEvent(parsed.eventName, parsed.payload, message);
    }
    return receivedDone;
  }

  async function sendQuestion(question, addVisitorMessage = true) {
    const trimmed = question.trim();
    if (!trimmed || isLoading) return;
    lastQuestion = trimmed;
    clearError();
    if (addVisitorMessage) appendBubble("visitor", trimmed);
    const assistant = appendBubble("assistant", "");
    input.value = "";
    setLoading(true);
    activeController = new AbortController();
    try {
      const response = await fetch(`${apiBase}/api/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
        body: JSON.stringify({ question: trimmed }),
        signal: activeController.signal,
      });
      if (!response.ok) {
        let detail = "";
        try {
          const payload = await response.json();
          detail = payload?.detail;
        } catch {
          detail = "";
        }
        throw new Error(SAFE_ERRORS.has(detail) ? detail : GENERIC_ERROR);
      }
      await readEventStream(response, assistant);
      assistant.typing.remove();
      if (assistant.textNode.textContent === MISSING_INFORMATION_TEXT) {
        addContactLink(assistant);
      }
      if (!assistant.textNode.textContent && assistant.sources.childElementCount === 0) {
        assistant.bubble.remove();
      }
    } catch (error) {
      assistant.typing.remove();
      if (!assistant.textNode.textContent && assistant.sources.childElementCount === 0) {
        assistant.bubble.remove();
      }
      if (error?.name !== "AbortError") {
        const message = SAFE_ERRORS.has(error?.message) ? error.message : GENERIC_ERROR;
        showError(message);
      }
    } finally {
      activeController = null;
      setLoading(false);
      if (!panel.hidden) input.focus();
    }
  }

  launcher.addEventListener("click", () => setOpen(true));
  closeButton.addEventListener("click", () => setOpen(false));
  input.addEventListener("input", () => {
    sendButton.disabled = isLoading || input.value.trim().length === 0;
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 110)}px`;
  });
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (!sendButton.disabled) form.requestSubmit();
    }
  });
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    void sendQuestion(input.value);
  });
  window.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !panel.hidden) setOpen(false);
  });
})();
