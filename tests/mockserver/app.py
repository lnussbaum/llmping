"""ASGI application and HTTP routing for the deterministic mock server."""

from __future__ import annotations

import json
from typing import Any

from .anthropic import _handle_anthropic
from .common import _read_body, _send_error
from .config import MockOpenAIServer
from .openai_chat import _handle_openai_chat
from .responses import _handle_responses


def make_app(server: MockOpenAIServer | None = None) -> Any:
    srv = server or MockOpenAIServer()

    async def app(scope, receive, send) -> None:
        if scope["type"] != "http":
            return
        path = scope.get("path", "/")
        method = scope.get("method", "GET")

        if method == "GET" and path == "/v1/models":
            models_payload: dict[str, Any] = {
                "object": "list",
                "data": [
                    {"id": name, "object": "model", "created": 0, "owned_by": "mock"}
                    for name in srv.models
                ],
            }
            bytes_ = json.dumps(models_payload).encode()
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-type", b"application/json")],
                }
            )
            await send({"type": "http.response.body", "body": bytes_})
            return

        body = await _read_body(receive)

        if method == "POST" and path == "/v1/messages":
            await _handle_anthropic(send, srv, body)
            return

        if method == "POST" and path == "/v1/responses":
            await _handle_responses(send, srv, body)
            return

        if method == "POST" and path == "/v1/chat/completions":
            await _handle_openai_chat(send, srv, body)
            return

        await _send_error(send, 404, f"not found: {method} {path}")

    return app
