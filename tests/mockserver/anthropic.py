"""Anthropic Messages request decoding and JSON/SSE wire encoding."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from .behavior import _anthropic_prompt, _anthropic_text, _plan_anthropic, _reply_for
from .common import _send_error, _split
from .config import MockOpenAIServer


def _anthropic_usage(prompt_chars: int, completion_tokens: int, system_chars: int) -> dict:
    # Anthropic's input_tokens excludes the cache buckets; the mock treats
    # the system prompt as a cache hit, so only the rest is uncached input.
    cached = max(0, system_chars // 4)
    uncached = max(0, (prompt_chars - system_chars) // 4)
    return {
        "input_tokens": max(1, uncached),
        "output_tokens": max(1, completion_tokens),
        "cache_read_input_tokens": cached,
    }


async def _send_anthropic_json(
    send, srv, model: str, blocks: list[dict], usage: dict, stop_reason: str
) -> None:
    payload = {
        "id": "msg_mock",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": stop_reason,
        "usage": usage,
    }
    body = json.dumps(payload).encode()
    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [
                (b"content-type", b"application/json"),
                (b"llm_provider-x-litellm-model-api-base", srv.MODEL_API_BASE.encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


async def _stream_anthropic(
    send, srv, model: str, blocks: list[dict], usage: dict, stop_reason: str
) -> None:
    async def emit(event: str, obj: dict) -> None:
        body = f"event: {event}\ndata: {json.dumps(obj)}\n\n".encode()
        await send({"type": "http.response.body", "body": body, "more_body": True})

    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [
                (b"content-type", b"text/event-stream"),
                (b"llm_provider-x-litellm-model-api-base", srv.MODEL_API_BASE.encode()),
            ],
        }
    )
    await asyncio.sleep(srv.first_chunk_ms / 1000.0)
    await emit(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": "msg_mock",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": None,
                "usage": usage,
            },
        },
    )
    for index, block in enumerate(blocks):
        btype = block.get("type")
        if btype == "thinking":
            await emit(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                },
            )
            await asyncio.sleep(srv.chunk_ms / 1000.0)
            await emit(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {"type": "thinking_delta", "thinking": block.get("thinking", "")},
                },
            )
        elif btype == "text":
            await emit(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {"type": "text", "text": ""},
                },
            )
            for piece in _split(block.get("text", ""), 4):
                await asyncio.sleep(srv.chunk_ms / 1000.0)
                await emit(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": "text_delta", "text": piece},
                    },
                )
        elif btype == "tool_use":
            await emit(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {
                        "type": "tool_use",
                        "id": block.get("id"),
                        "name": block.get("name"),
                        "input": {},
                    },
                },
            )
            for piece in _split(json.dumps(block.get("input") or {}), 4):
                await asyncio.sleep(srv.chunk_ms / 1000.0)
                await emit(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": "input_json_delta", "partial_json": piece},
                    },
                )
        await emit("content_block_stop", {"type": "content_block_stop", "index": index})
    await emit(
        "message_delta",
        {"type": "message_delta", "delta": {"stop_reason": stop_reason}, "usage": usage},
    )
    await emit("message_stop", {"type": "message_stop"})
    await send({"type": "http.response.body", "body": b"", "more_body": False})


async def _handle_anthropic(send, srv: MockOpenAIServer, body: bytes) -> None:
    data: dict[str, Any] = json.loads(body.decode())
    model = data.get("model", "")
    if model in srv.fail_models:
        await _send_error(send, 503, f"model {model} is loading")
        return
    messages = data.get("messages") or []
    prompt = _anthropic_prompt(data)
    system_chars = len(_anthropic_text(data.get("system")))
    tools = [tool for tool in (data.get("tools") or []) if isinstance(tool, dict)]
    choice = data.get("tool_choice") or {}
    forced = None
    if isinstance(choice, dict) and choice.get("type") == "tool":
        forced = choice.get("name")
    if forced and model in srv.no_named_tool_choice_models:
        await _send_error(
            send,
            400,
            "Validation: `tool_choice` a named tool is not supported in "
            "thinking mode; use `auto` or `none`, or disable thinking",
        )
        return

    calls = _plan_anthropic(messages, tools, model, srv)
    if calls:
        blocks = [
            {"type": "tool_use", "id": call_id, "name": name, "input": args}
            for call_id, name, args in calls
        ]
        stop_reason = "tool_use"
        completion_tokens = 8
    else:
        content, reasoning = _reply_for(prompt, model, srv)
        blocks = []
        if reasoning:
            blocks.append({"type": "thinking", "thinking": reasoning, "signature": "mock"})
        if content:
            blocks.append({"type": "text", "text": content})
        stop_reason = "end_turn"
        completion_tokens = max(1, len(content) // 4)

    usage = _anthropic_usage(len(prompt), completion_tokens, system_chars)
    if data.get("stream"):
        await _stream_anthropic(send, srv, model, blocks, usage, stop_reason)
    else:
        await _send_anthropic_json(send, srv, model, blocks, usage, stop_reason)
