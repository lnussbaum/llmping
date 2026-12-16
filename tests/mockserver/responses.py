"""OpenAI Responses request decoding and JSON/SSE wire encoding."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from .behavior import _plan_responses, _reply_for, _responses_prompt, _responses_text
from .common import _send_error, _split
from .config import MockOpenAIServer


def _responses_usage(prompt_chars: int, completion_tokens: int, system_chars: int) -> dict:
    return {
        "input_tokens": max(1, prompt_chars // 4),
        "output_tokens": max(1, completion_tokens),
        "input_tokens_details": {"cached_tokens": max(0, system_chars // 4)},
    }


def _responses_item_text(content: str) -> dict:
    return {
        "type": "message",
        "id": "msg_mock",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": content, "annotations": []}],
    }


def _responses_item_reasoning(text: str) -> dict:
    return {
        "type": "reasoning",
        "id": "rs_mock",
        "summary": [{"type": "summary_text", "text": text}],
    }


def _responses_item_call(call_id: str, name: str, args: dict) -> dict:
    return {
        "type": "function_call",
        "id": f"fc_{call_id}",
        "call_id": call_id,
        "name": name,
        "arguments": json.dumps(args),
        "status": "completed",
    }


async def _send_responses_json(send, srv, response: dict) -> None:
    body = json.dumps(response).encode()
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


async def _stream_responses(send, srv, items: list[dict], usage: dict) -> None:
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
        "response.created",
        {
            "type": "response.created",
            "response": {
                "id": "resp_mock",
                "object": "response",
                "status": "in_progress",
                "output": [],
                "usage": None,
            },
        },
    )
    for index, item in enumerate(items):
        kind = item.get("type")
        item_id = item.get("id") or f"item_{index}"
        if kind == "reasoning":
            await emit(
                "response.output_item.added",
                {
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": {"type": "reasoning", "id": item_id, "summary": []},
                },
            )
            await asyncio.sleep(srv.chunk_ms / 1000.0)
            text = "".join(
                part.get("text", "") for part in item.get("summary") or [] if isinstance(part, dict)
            )
            await emit(
                "response.reasoning_summary_text.delta",
                {
                    "type": "response.reasoning_summary_text.delta",
                    "item_id": item_id,
                    "output_index": index,
                    "summary_index": 0,
                    "delta": text,
                },
            )
            await emit(
                "response.output_item.done",
                {"type": "response.output_item.done", "output_index": index, "item": item},
            )
        elif kind == "message":
            await emit(
                "response.output_item.added",
                {
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": {
                        "type": "message",
                        "id": item_id,
                        "role": "assistant",
                        "status": "in_progress",
                        "content": [],
                    },
                },
            )
            text = "".join(
                part.get("text", "") for part in item.get("content") or [] if isinstance(part, dict)
            )
            for piece in _split(text, 4):
                await asyncio.sleep(srv.chunk_ms / 1000.0)
                await emit(
                    "response.output_text.delta",
                    {
                        "type": "response.output_text.delta",
                        "item_id": item_id,
                        "output_index": index,
                        "content_index": 0,
                        "delta": piece,
                    },
                )
            await emit(
                "response.output_text.done",
                {
                    "type": "response.output_text.done",
                    "item_id": item_id,
                    "output_index": index,
                    "content_index": 0,
                    "text": text,
                },
            )
            await emit(
                "response.output_item.done",
                {"type": "response.output_item.done", "output_index": index, "item": item},
            )
        elif kind == "function_call":
            await emit(
                "response.output_item.added",
                {
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": {
                        "type": "function_call",
                        "id": item_id,
                        "call_id": item.get("call_id"),
                        "name": item.get("name"),
                        "arguments": "",
                        "status": "in_progress",
                    },
                },
            )
            args = item.get("arguments") or "{}"
            for piece in _split(args, 4):
                await asyncio.sleep(srv.chunk_ms / 1000.0)
                await emit(
                    "response.function_call_arguments.delta",
                    {
                        "type": "response.function_call_arguments.delta",
                        "item_id": item_id,
                        "output_index": index,
                        "delta": piece,
                    },
                )
            await emit(
                "response.function_call_arguments.done",
                {
                    "type": "response.function_call_arguments.done",
                    "item_id": item_id,
                    "output_index": index,
                    "arguments": args,
                },
            )
            await emit(
                "response.output_item.done",
                {"type": "response.output_item.done", "output_index": index, "item": item},
            )
    await emit(
        "response.completed",
        {
            "type": "response.completed",
            "response": {
                "id": "resp_mock",
                "object": "response",
                "status": "completed",
                "output": items,
                "usage": usage,
            },
        },
    )
    await send({"type": "http.response.body", "body": b"", "more_body": False})


async def _handle_responses(send, srv: MockOpenAIServer, body: bytes) -> None:
    data: dict[str, Any] = json.loads(body.decode())
    model = data.get("model", "")
    if model in srv.fail_models:
        await _send_error(send, 503, f"model {model} is loading")
        return
    items_in = data.get("input") or []
    if isinstance(items_in, str):
        items_in = [{"role": "user", "content": items_in}]
    prompt = _responses_prompt({**data, "input": items_in})
    system_chars = len(_responses_text(data.get("instructions")))
    tools = [tool for tool in (data.get("tools") or []) if isinstance(tool, dict)]
    choice = data.get("tool_choice") or {}
    forced = None
    if isinstance(choice, dict) and choice.get("type") == "function":
        forced = choice.get("name")
    if forced and model in srv.no_named_tool_choice_models:
        await _send_error(
            send,
            400,
            "Validation: a named tool_choice is not supported in thinking mode",
        )
        return

    calls = _plan_responses(items_in, tools, model, srv)
    if calls:
        output = [_responses_item_call(call_id, name, args) for call_id, name, args in calls]
        completion_tokens = 8
    else:
        content, reasoning = _reply_for(prompt, model, srv)
        output = []
        if reasoning:
            output.append(_responses_item_reasoning(reasoning))
        if content:
            output.append(_responses_item_text(content))
        completion_tokens = max(1, len(content) // 4)

    usage = _responses_usage(len(prompt), completion_tokens, system_chars)
    response = {
        "id": "resp_mock",
        "object": "response",
        "status": "completed",
        "output": output,
        "usage": usage,
    }
    if data.get("stream"):
        await _stream_responses(send, srv, output, usage)
    else:
        await _send_responses_json(send, srv, response)
