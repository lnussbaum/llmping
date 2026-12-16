"""Server fingerprint fields: what names the backend that actually answered.

A gateway can serve one model name from several upstreams, and an upstream
can change under a model name without the API objecting. The fields below
are read from every successful reply, whatever the wire protocol, and
`--fingerprint` reports them per round, in the summary and in the JSON
report.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Any

# Hardcoded for now; a CLI-selectable set may follow.
# Top-level members of the response object. OpenAI's `system_fingerprint`
# names the backend configuration the model ran with.
RESPONSE_FIELDS: tuple[str, ...] = ("system_fingerprint",)
# Response headers, matched case-insensitively. LiteLLM's own
# `x-litellm-model-api-base` names the upstream it called, and LiteLLM
# forwards an upstream's headers under a `llm_provider-` prefix — so this
# is that header as seen through a second proxy.
RESPONSE_HEADERS: tuple[str, ...] = ("llm_provider-x-litellm-model-api-base",)


def capture(headers: Mapping[str, str] | None, body: Any) -> dict[str, Any]:
    """The fingerprint fields one reply carried.

    ``headers`` are the reply's response headers; ``body`` is its top-level
    object — a chat completion, a response, a message, or the one stream
    event that carries it. A field the server left out, sent as ``null`` or
    sent empty is left out here too: an absent fingerprint is no
    fingerprint, and ``null`` must not pass for a backend. Header names are
    keyed lowercase.
    """
    found: dict[str, Any] = {}
    if isinstance(body, Mapping):
        for name in RESPONSE_FIELDS:
            value = body.get(name)
            if value is not None and value != "":
                found[name] = value
    for name in RESPONSE_HEADERS:
        value = _header(headers, name)
        if value:
            found[name] = value
    return found


def keep_first(target: dict[str, Any], found: Mapping[str, Any]) -> None:
    """Merge ``found`` into ``target``; the first value seen for a field wins.

    A stream spreads a reply over several events (every chat chunk repeats
    the fingerprint; only the terminal Responses event carries the whole
    response object), so the pieces are merged into one fingerprint.
    """
    for name, value in found.items():
        target.setdefault(name, value)


def distinct(found: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """``found`` without repeats, in first-seen order.

    A round keeps the fingerprint of each of its turns; this is what there
    is to show for it — one line per backend that answered.
    """
    unique: list[dict[str, Any]] = []
    for item in found:
        as_dict = dict(item)
        if as_dict not in unique:
            unique.append(as_dict)
    return unique


def format_fields(fields: Mapping[str, Any]) -> str:
    """``fields`` as ``name=value`` tokens, strings as sent and anything
    else as JSON — the same spelling on the live line and in the summary."""
    return " ".join(
        f"{name}={value if isinstance(value, str) else json.dumps(value)}"
        for name, value in fields.items()
    )


def _header(headers: Mapping[str, str] | None, name: str) -> str | None:
    """Value of header ``name``, whatever case the server spelled it in."""
    if not headers:
        return None
    for key, value in headers.items():
        if key.lower() == name:
            return value
    return None
