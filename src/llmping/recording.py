"""HTTP exchange-recording helpers, independent of filesystem run dirs."""

from __future__ import annotations

from collections.abc import Mapping

_SENSITIVE_HEADERS = {
    "authorization",
    "x-api-key",
    "api-key",
    "proxy-authorization",
    "cookie",
    "set-cookie",
    "proxy-authenticate",
    "www-authenticate",
}


def redact_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Mask credential-bearing header values for the HTTP dump."""
    return {k: ("***" if k.lower() in _SENSITIVE_HEADERS else v) for k, v in headers.items()}
