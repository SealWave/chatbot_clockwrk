"""Browser-level checks for the served widget and its API integration."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from shutil import which
from urllib.error import URLError
from urllib.request import urlopen

import pytest
from playwright.sync_api import Browser, sync_playwright


@pytest.fixture(scope="module")
def local_server() -> Iterator[str]:
    """Run the local FastAPI application on an available loopback port."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

    server_env = os.environ.copy()
    server_env["GEMINI_API_KEY"] = ""
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "error",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=server_env,
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(80):
            if process.poll() is not None:
                raise RuntimeError("The FastAPI test server exited during startup.")
            try:
                with urlopen(f"{base_url}/api/health", timeout=0.25):
                    break
            except (OSError, URLError):
                time.sleep(0.1)
        else:
            raise RuntimeError("The FastAPI test server did not become ready.")
        yield base_url
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    """Launch the installed Playwright Chromium browser."""
    with sync_playwright() as playwright:
        yield playwright.chromium.launch(
            headless=True,
            executable_path=which("chromium"),
        )


def _send(page, question: str) -> None:
    """Submit a chat question through the widget composer."""
    page.get_by_role("textbox", name="Message").fill(question)
    page.get_by_role("button", name="Send message").click()


def test_widget_loads_streams_greetings_and_shows_unavailable_provider(
    browser: Browser, local_server: str
) -> None:
    """Exercise the demo, stream greetings, unavailable errors, and API override."""
    page = browser.new_page(viewport={"width": 1365, "height": 900})
    requests: list[str] = []
    page.on("request", lambda request: requests.append(request.url))
    page.goto(f"{local_server}/demo", wait_until="networkidle")

    assert page.get_by_text("website here", exact=True).is_visible()
    assert (
        page.locator("body").evaluate(
            "element => getComputedStyle(element).backgroundColor"
        )
        == "rgb(209, 210, 208)"
    )

    page.get_by_role("button", name="Open Clockwrk chat").click()
    dialog = page.get_by_role("dialog", name="Clockwrk chat")
    assert dialog.is_visible()

    with page.expect_response(
        lambda response: response.url == f"{local_server}/api/chat/stream"
        and response.request.method == "POST"
    ):
        _send(page, "Good morning")
    greeting = page.locator('[data-role="assistant-message"] .message-text').last
    greeting.wait_for(state="visible")
    assert "Clockwrk assistant" in (greeting.text_content() or "")
    assert f"{local_server}/api/chat/stream" in requests

    _send(page, "What services do you offer?")
    alert = page.get_by_role("alert")
    alert.wait_for(state="visible")
    assert "knowledge service is not configured" in (alert.text_content() or "")
    assert page.get_by_role("button", name="Retry").is_enabled()

    page.set_viewport_size({"width": 390, "height": 844})
    panel_bounds = page.locator("[role=dialog]").bounding_box()
    assert panel_bounds is not None
    assert panel_bounds["width"] <= 370
    assert panel_bounds["x"] >= 0

    configured_page = browser.new_page()
    configured_page.goto(f"{local_server}/demo", wait_until="networkidle")
    configured_api = local_server.replace("127.0.0.1", "localhost")
    configured_page.evaluate(
        """base => {
          document.querySelector('[data-clockwrk-host]').remove();
          const script = document.createElement('script');
          script.src = `${base}/widget.js`;
          script.setAttribute('data-api-url', base);
          document.body.append(script);
        }""",
        configured_api,
    )
    configured_page.get_by_role("button", name="Open Clockwrk chat").wait_for()
    configured_page.get_by_role("button", name="Open Clockwrk chat").click()
    with configured_page.expect_response(
        lambda response: response.url == f"{configured_api}/api/chat/stream"
        and response.request.method == "POST"
    ):
        _send(configured_page, "Hello")
    configured_greeting = configured_page.locator(
        '[data-role="assistant-message"] .message-text'
    ).last
    configured_greeting.wait_for(state="visible")
    assert "Clockwrk assistant" in (configured_greeting.text_content() or "")
    configured_page.close()
    page.close()
