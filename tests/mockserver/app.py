"""ASGI application and HTTP routing for the deterministic mock server."""

from __future__ import annotations

from typing import Any

from .anthropic import _handle_anthropic
from .common import _read_body, _send_error, _send_json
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
            await _send_json(send, models_payload)
            return

        if method == "GET" and path == "/v1/model/info":
            if not srv.serve_model_info:
                await _send_error(send, 404, f"not found: {method} {path}")
                return
            await _send_json(send, {"data": srv.model_info})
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
