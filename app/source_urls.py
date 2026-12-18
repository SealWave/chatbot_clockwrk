"""Allowlist for citation URLs exposed by the chatbot."""

from urllib.parse import urlsplit

ALLOWED_SOURCE_PATHS = {"", "/", "/services"}
ALLOWED_SOURCE_FRAGMENTS = {"", "process", "pricing", "faq"}


def is_trusted_source_url(value: str) -> bool:
    """Return whether a URL points to an approved Clockwrk source section."""
    parsed = urlsplit(value)
    try:
        port = parsed.port
    except ValueError:
        return False
    return (
        parsed.scheme == "https"
        and parsed.hostname == "clockwrk.io"
        and port in {None, 443}
        and parsed.username is None
        and parsed.password is None
        and parsed.path in ALLOWED_SOURCE_PATHS
        and parsed.query == ""
        and parsed.fragment in ALLOWED_SOURCE_FRAGMENTS
    )
