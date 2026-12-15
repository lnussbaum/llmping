"""Protocol-independent ASGI and chunking helpers for the mock server."""

from __future__ import annotations

import json


async def _read_body(receive) -> bytes:
    body = b""
    while True:
        msg = await receive()
        if msg["type"] != "http.request":
            continue
        chunk = msg.get("body", b"")
        if chunk is not None and not isinstance(chunk, bytes):
            continue
        body += chunk or b""
        if not msg.get("more_body", False):
            return body


async def _send_json(send, payload: object) -> None:
    body = json.dumps(payload).encode()
    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-type", b"application/json")],
        }
    )
    await send({"type": "http.response.body", "body": body})


async def _send_error(send, status: int, message: str) -> None:
    body = json.dumps({"error": {"message": message}}).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [(b"content-type", b"application/json")],
        }
    )
    await send({"type": "http.response.body", "body": body})


def _split(s: str, size: int) -> list[str]:
    if not s:
        return [""]
    return [s[i : i + size] for i in range(0, len(s), size)]
